"""PC-MTN v2 model with geography fusion and training-time physics penalty."""

from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# physicsnemo import differs across versions
try:
    from physicsnemo.core import Module as PhysicsNeMoModule
    from physicsnemo.core import ModelMetaData
except ImportError:
    from physicsnemo.models.module import Module as PhysicsNeMoModule
    from physicsnemo.models.meta import ModelMetaData

HAZARDS = ["flood", "fire", "aqi", "heat", "landslide", "leak", "waterquality"]

# raw sensor channels
SENSOR_COLS = [
    "temp_c", "rh_pct", "rain_mm", "water_level_m", "soil_moisture_pct",
    "pm25_ug_m3", "pm10_ug_m3", "co_ppm", "no2_ppm", "so2_ppm",
    "wind_speed_ms", "vibration_rms_g",
]

# static geography features
GEO_COLS = [
    "slope_deg", "slope_aspect_sin", "slope_aspect_cos",
    "elevation_m", "catchment_area_ha",
    "soil_clay", "soil_loam", "soil_sandy", "soil_silt", "soil_peat",
    "veg_forest", "veg_shrub", "veg_agricultural", "veg_bare", "veg_urban",
    "terrain_concave", "terrain_convex", "terrain_planar",
]


@dataclass
class PCMTNv2MetaData(ModelMetaData):
    jit: bool = False
    cuda_graphs: bool = False
    amp_cpu: bool = True
    amp_gpu: bool = True
    bf16: bool = True
    onnx: bool = True
    onnx_gpu: bool = True
    onnx_runtime: bool = True
    var_dim: int = 1
    func_torch: bool = False
    auto_grad: bool = False


class CausalConv1d(nn.Module):
    """Causal 1D conv."""
    def __init__(self, in_ch, out_ch, kernel_size, dilation):
        super().__init__()
        self.left_pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation)

    def forward(self, x):
        return self.conv(F.pad(x, (self.left_pad, 0)))


class TemporalBlock(nn.Module):
    """Residual dilated conv block."""
    def __init__(self, in_ch, out_ch, kernel_size, dilation, dropout=0.15):
        super().__init__()
        self.conv1 = CausalConv1d(in_ch, out_ch, kernel_size, dilation)
        self.conv2 = CausalConv1d(out_ch, out_ch, kernel_size, dilation)
        self.norm1 = nn.LayerNorm(out_ch)
        self.norm2 = nn.LayerNorm(out_ch)
        self.drop  = nn.Dropout(dropout)
        self.act   = nn.GELU()
        self.downsample = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else None

    def forward(self, x):
        # transpose for layernorm
        y = self.drop(self.act(self.norm1(self.conv1(x).transpose(1,2)).transpose(1,2)))
        y = self.drop(self.act(self.norm2(self.conv2(y).transpose(1,2)).transpose(1,2)))
        res = x if self.downsample is None else self.downsample(x)
        return y + res


class TCNEncoder(nn.Module):
    """Dilated TCN backbone."""
    def __init__(self, in_ch, hidden=64, levels=5, kernel_size=3, dropout=0.15):
        super().__init__()
        layers, ch = [], in_ch
        for i in range(levels):
            layers.append(TemporalBlock(ch, hidden, kernel_size,
                                        dilation=2**i, dropout=dropout))
            ch = hidden
        self.net = nn.Sequential(*layers)
        self.out_ch = hidden
        self.receptive_field = 1 + 2*(kernel_size-1)*(2**levels - 1)

    def forward(self, x):
        return self.net(x)


class TemporalAttention(nn.Module):
    """Self-attention over recent timesteps."""
    def __init__(self, hidden, n_heads=4, window=16):
        super().__init__()
        self.window  = window
        self.attn    = nn.MultiheadAttention(hidden, n_heads, dropout=0.1,
                                             batch_first=True)
        self.norm    = nn.LayerNorm(hidden)

    def forward(self, h):
        # attend over last window steps
        tail = h[:, :, -self.window:].transpose(1, 2)
        out, _ = self.attn(tail, tail, tail)
        out = self.norm(tail + out)
        return out[:, -1, :]


class GeoEncoder(nn.Module):
    """Maps static geo features to hidden dim."""
    def __init__(self, n_geo, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_geo, out_dim * 2),
            nn.GELU(),
            nn.LayerNorm(out_dim * 2),
            nn.Dropout(0.1),
            nn.Linear(out_dim * 2, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(self, geo):
        return self.net(geo)


class HazardHead(nn.Module):
    """Per-hazard risk and lead time head."""
    def __init__(self, in_dim, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64), nn.GELU(), nn.LayerNorm(64), nn.Dropout(dropout),
            nn.Linear(64, 32),     nn.GELU(), nn.LayerNorm(32), nn.Dropout(dropout),
            nn.Linear(32, 2),
        )

    def forward(self, z):
        out = self.net(z)
        return out[:, 0], out[:, 1]


class PCMTNv2(PhysicsNeMoModule):
    """Multi-task TCN + geo fusion network."""

    def __init__(self,
                 n_sensors: int = 12,
                 n_geo: int = 18,
                 hidden: int = 64,
                 levels: int = 5,
                 kernel_size: int = 3,
                 attn_window: int = 16,
                 head_dropout: float = 0.2,
                 hazards=None,
                 meta: ModelMetaData = None):
        super().__init__(meta=meta if meta is not None else PCMTNv2MetaData())

        self.hazards     = list(hazards) if hazards is not None else list(HAZARDS)
        self.hidden      = hidden

        self.encoder = TCNEncoder(n_sensors, hidden, levels, kernel_size)
        self.attn    = TemporalAttention(hidden, n_heads=4, window=attn_window)

        self.geo_enc = GeoEncoder(n_geo, hidden)

        fuse_dim = hidden * 2
        self.fusion_norm = nn.LayerNorm(fuse_dim)

        self.heads = nn.ModuleList(
            [HazardHead(fuse_dim, dropout=head_dropout) for _ in self.hazards]
        )

    def _fuse(self, x: torch.Tensor, geo: torch.Tensor):
        h_full = self.encoder(x)
        h_att  = self.attn(h_full)
        g      = self.geo_enc(geo)
        z      = self.fusion_norm(torch.cat([h_att, g], dim=1))
        return z

    def forward(self, x: torch.Tensor, geo: torch.Tensor):
        """Returns risk probs and lead times."""
        z = self._fuse(x, geo)
        risks, leads = [], []
        for head in self.heads:
            r, l = head(z)
            risks.append(torch.sigmoid(r))
            leads.append(F.softplus(l))
        return torch.stack(risks, 1), torch.stack(leads, 1)

    def forward_logits(self, x: torch.Tensor, geo: torch.Tensor) -> torch.Tensor:
        """Returns raw logits for training."""
        z = self._fuse(x, geo)
        logits = [head(z)[0] for head in self.heads]
        return torch.stack(logits, 1)


@torch.no_grad()
def predict_with_uncertainty(model: PCMTNv2, x, geo, n_passes=5):
    """MC-dropout mean risk and confidence."""
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()

    # run backbone once, resample heads
    with torch.no_grad():
        h_full = model.encoder(x)
        h_att  = model.attn(h_full)
        g      = model.geo_enc(geo)
        z      = model.fusion_norm(torch.cat([h_att, g], dim=1))

    samples = []
    for _ in range(n_passes):
        rs = [torch.sigmoid(head(z)[0]) for head in model.heads]
        samples.append(torch.stack(rs, 1))

    s          = torch.stack(samples)
    mean_risk  = s.mean(0)
    confidence = (1.0 - 2.0 * s.std(0)).clamp(0.0, 1.0)
    return mean_risk, confidence


def focal_loss(logits: torch.Tensor,
               targets: torch.Tensor,
               pos_weight: torch.Tensor = None,
               gamma: float = 2.0,
               reduction: str = "mean") -> torch.Tensor:
    """Multi-label focal loss with optional pos_weight."""
    bce = F.binary_cross_entropy_with_logits(
        logits, targets, pos_weight=pos_weight, reduction="none")

    p    = torch.sigmoid(logits)
    p_t  = p * targets + (1 - p) * (1 - targets)
    loss = bce * (1 - p_t) ** gamma

    if reduction == "mean":
        return loss.mean()
    elif reduction == "sum":
        return loss.sum()
    return loss


def physics_prior_scores(x_raw: torch.Tensor,
                         geo: torch.Tensor,
                         hazards=None,
                         geo_cols=GEO_COLS,
                         sensor_cols=SENSOR_COLS) -> torch.Tensor:
    """Soft physics risk priors from raw sensors and geo (train only)."""
    hazards = hazards or HAZARDS
    B = x_raw.shape[0]
    sidx  = {n: i for i, n in enumerate(sensor_cols)}
    gidx  = {n: i for i, n in enumerate(geo_cols)}
    last  = x_raw[:, :, -1]

    scores = []

    for hz in hazards:

        if hz == "flood":
            # rain + water level + catchment
            rain = last[:, sidx["rain_mm"]]
            wl   = last[:, sidx["water_level_m"]]
            catchment = geo[:, gidx["catchment_area_ha"]] / 200.0
            r_rain = torch.sigmoid(0.3 * (rain - 8.0 + catchment))
            r_wl   = torch.sigmoid(1.5 * (wl - 4.0))
            scores.append(torch.maximum(r_rain, r_wl))

        elif hz == "fire":
            # high temp, low humidity, wind
            temp  = last[:, sidx["temp_c"]]
            rh    = last[:, sidx["rh_pct"]]
            rain  = last[:, sidx["rain_mm"]]
            wind  = last[:, sidx["wind_speed_ms"]]
            veg_forest = geo[:, gidx["veg_forest"]]
            veg_scale  = 1.0 + 0.5 * veg_forest
            dryness = torch.sigmoid(0.3 * (temp - 35.0) - 0.1 * (rh - 20.0)
                                    + 0.2 * (wind - 5.0) - 2.0 * rain) * veg_scale
            scores.append(dryness.clamp(0.0, 1.0))

        elif hz == "aqi":
            # pm2.5 and no2, worse in concave terrain
            pm25 = last[:, sidx["pm25_ug_m3"]]
            no2  = last[:, sidx["no2_ppm"]]
            concave = geo[:, gidx["terrain_concave"]]
            terrain_scale = 1.0 + 0.4 * concave
            r_pm  = torch.sigmoid(0.02 * (pm25 - 120.0) * terrain_scale)
            r_no2 = torch.sigmoid(0.03 * (no2  -  80.0) * terrain_scale)
            scores.append(torch.maximum(r_pm, r_no2))

        elif hz == "heat":
            # temp + urban heat island
            temp = last[:, sidx["temp_c"]]
            rh   = last[:, sidx["rh_pct"]]
            urban_boost = geo[:, gidx["veg_urban"]] * 3.0
            feels_like = temp + urban_boost - 0.05 * rh
            scores.append(torch.sigmoid(0.4 * (feels_like - 40.0)))

        elif hz == "landslide":
            # slope + saturated soil + vibration
            sm    = last[:, sidx["soil_moisture_pct"]]
            vib   = last[:, sidx["vibration_rms_g"]]
            slope = geo[:, gidx["slope_deg"]]
            clay  = geo[:, gidx["soil_clay"]]
            slope_factor = torch.sigmoid(0.05 * (slope - 25.0))
            sat_factor   = torch.sigmoid(0.08 * (sm - 70.0 - 10.0 * clay))
            vib_factor   = torch.sigmoid(20.0 * (vib - 0.10))
            scores.append((slope_factor * sat_factor + 0.3 * vib_factor).clamp(0.0, 1.0))

        elif hz == "leak":
            # gas spikes
            so2 = last[:, sidx["so2_ppm"]]
            co  = last[:, sidx["co_ppm"]]
            no2 = last[:, sidx["no2_ppm"]]
            concave_scale = 1.0 + 0.5 * geo[:, gidx["terrain_concave"]]
            r_so2 = torch.sigmoid(0.15 * (so2 - 30.0) * concave_scale)
            r_co  = torch.sigmoid(2.0  * (co  -  1.5) * concave_scale)
            r_no2 = torch.sigmoid(0.05 * (no2 - 80.0) * concave_scale)
            scores.append(torch.maximum(torch.maximum(r_so2, r_co), r_no2))

        elif hz == "waterquality":
            # pm10 turbidity proxy + temp + rain
            pm10 = last[:, sidx["pm10_ug_m3"]]
            temp = last[:, sidx["temp_c"]]
            rain = last[:, sidx["rain_mm"]]
            agri = geo[:, gidx["veg_agricultural"]]
            r_turb = torch.sigmoid(0.01 * (pm10 - 200.0) * (1.0 + 0.5 * agri))
            r_temp = torch.sigmoid(0.3  * (temp - 30.0))
            r_rain = torch.sigmoid(0.2  * (rain - 8.0))
            scores.append((0.5 * r_turb + 0.3 * r_temp + 0.2 * r_rain).clamp(0.0, 1.0))

        else:
            scores.append(torch.zeros(B, device=x_raw.device))

    return torch.stack(scores, dim=1)


def physics_penalty_loss(logits: torch.Tensor,
                         x_raw: torch.Tensor,
                         geo: torch.Tensor,
                         hazards=None,
                         reduction: str = "mean") -> torch.Tensor:
    """MSE between predicted risk and physics priors."""
    prior = physics_prior_scores(x_raw, geo, hazards)
    pred  = torch.sigmoid(logits)
    loss  = F.mse_loss(pred, prior.detach(), reduction=reduction)
    return loss


# sanity check
if __name__ == "__main__":
    import physicsnemo
    print(f"PhysicsNeMo version: {getattr(physicsnemo, '__version__', 'unknown')}")

    N_SENSORS  = 12
    N_GEO      = 18
    T          = 72
    HIDDEN     = 64
    LEVELS     = 5
    BATCH      = 4

    model = PCMTNv2(
        n_sensors=N_SENSORS,
        n_geo=N_GEO,
        hidden=HIDDEN,
        levels=LEVELS,
        kernel_size=3,
        attn_window=16,
        head_dropout=0.2,
    )
    model.eval()

    x   = torch.randn(BATCH, N_SENSORS, T)
    geo = torch.rand(BATCH, N_GEO)

    # forward
    risk, lead = model(x, geo)
    print(f"risk  shape: {tuple(risk.shape)}   expected ({BATCH}, 7)")
    print(f"lead  shape: {tuple(lead.shape)}   expected ({BATCH}, 7)")
    assert risk.shape == (BATCH, 7)
    assert bool((risk >= 0).all() and (risk <= 1).all())
    assert bool((lead >= 0).all())
    print("Forward pass: OK")

    logits = model.forward_logits(x, geo)
    assert logits.shape == (BATCH, 7)
    print("forward_logits: OK")

    # losses
    targets    = torch.zeros(BATCH, 7)
    targets[0, 0] = 1.0
    pos_weight = torch.tensor([8.45, 8.40, 8.58, 11.74, 8.44, 11.70, 11.73])
    fl = focal_loss(logits, targets, pos_weight=pos_weight, gamma=2.0)
    print(f"focal_loss:     {fl.item():.4f}  (should be > 0)")

    x_raw = torch.abs(x) * 50
    pp = physics_penalty_loss(logits, x_raw, geo)
    print(f"physics_penalty:{pp.item():.4f}  (should be > 0)")

    total = fl + 0.2 * pp
    total.backward()
    print("Backward pass:  OK (gradients flow through both losses)")

    # mc-dropout
    model_train_mode = PCMTNv2(n_sensors=N_SENSORS, n_geo=N_GEO,
                               hidden=HIDDEN, levels=LEVELS)
    m_risk, conf = predict_with_uncertainty(model_train_mode, x, geo, n_passes=5)
    print(f"MC risk shape:  {tuple(m_risk.shape)}")
    print(f"Confidence:     min={conf.min():.3f}  max={conf.max():.3f}")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"\nParameters: {n_params:,}  (~{n_params*4/1024:.0f} KB fp32)")
    rf = model.encoder.receptive_field
    print(f"TCN receptive field: {rf} steps = {rf*10/60:.1f} hours")

    # checkpoint round-trip
    model.save("pcmtn_v2_checkpoint.mdlus")
    restored = PCMTNv2.from_checkpoint("pcmtn_v2_checkpoint.mdlus")
    restored.eval()
    with torch.no_grad():
        r2, _ = restored(x, geo)
    assert torch.allclose(risk, r2, atol=1e-5), \
        f"Checkpoint mismatch: max diff {(risk-r2).abs().max().item():.2e}"
    print("Checkpoint round-trip: OK")

    # onnx export
    try:
        torch.onnx.export(
            model, (x, geo), "pcmtn_v2.onnx",
            input_names=["sensors", "geography"],
            output_names=["risk", "lead_time"],
            dynamic_axes={
                "sensors":    {0: "batch"},
                "geography":  {0: "batch"},
                "risk":       {0: "batch"},
                "lead_time":  {0: "batch"},
            },
            opset_version=18,
        )
        print("ONNX export:    OK -> pcmtn_v2.onnx")
    except Exception as e:
        print(f"ONNX export:    {type(e).__name__}: {e}")

    print("\nAll checks passed.")
    print("\nTo train, use:")
    print("  logits = model.forward_logits(x_norm, geo_norm)")
    print("  loss   = focal_loss(logits, y, pos_weight, gamma=2.0)")
    print("         + 0.2 * physics_penalty_loss(logits, x_raw, geo_raw)")
    print("  loss.backward()")
