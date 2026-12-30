"""Publication-grade figures.

Every builder takes the report context (a mapping of table name -> DataFrame) and an output
path, and returns the path it wrote or ``None`` when the required data are absent. Figures
are deterministic: no random jitter seeds are left unset and no interactive backend is used.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from insilico_derm.logging_utils import get_logger

LOG = get_logger(__name__)

# Traffic-light palette used by every categorical hazard figure.
FLAG_COLORS = {"GREEN": "#2e9e5b", "AMBER": "#e8a33d", "RED": "#c0392b",
               "LOW_CONCERN": "#2e9e5b", "MODERATE": "#e8a33d",
               "MODERATE_IRRITATION_ALERT": "#e8a33d", "HIGH": "#c0392b",
               "HIGH_CORROSION_ALERT": "#c0392b"}
LAYER_COLORS = {
    "pct_surface_occlusive": "#b0bec5",
    "pct_stratum_corneum": "#f6c667",
    "pct_viable_epidermis": "#6aa9d8",
    "pct_papillary_reticular_dermis": "#9b6ab5",
}
LAYER_LABELS = {
    "pct_surface_occlusive": "Surface / occlusive film",
    "pct_stratum_corneum": "Stratum corneum",
    "pct_viable_epidermis": "Viable epidermis",
    "pct_papillary_reticular_dermis": "Papillary / reticular dermis",
}


def _plt() -> Any:
    try:
        import matplotlib
    except ImportError as exc:  # pragma: no cover - optional extra
        raise ImportError(
            "figures need the 'reports' extra: pip install 'insilico-derm[reports]'"
        ) from exc
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.autolayout": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": ":",
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "savefig.bbox": "tight",
        }
    )
    return plt


def _save(fig: Any, path: Path, dpi: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    _plt().close(fig)
    return path


def _get(ctx: Mapping[str, Any], key: str) -> pd.DataFrame:
    value = ctx.get(key)
    return value if isinstance(value, pd.DataFrame) else pd.DataFrame()


# --------------------------------------------------------------------------- figures


def ranked_affinity(ctx: Mapping[str, Any], path: Path, dpi: int = 200) -> Path | None:
    """Lollipop plot of the best docking score per ingredient, with control baselines."""
    affinity = _get(ctx, "docking_affinity_matrix")
    if affinity.empty:
        return None
    plt = _plt()
    best = (
        affinity.sort_values("dg_kcal_mol")
        .groupby("ligand", as_index=False)
        .first()
        .sort_values("dg_kcal_mol")
    )
    controls = set(ctx.get("control_ligands", []) or [])
    fig, ax = plt.subplots(figsize=(7.2, max(2.6, 0.32 * len(best) + 1.4)))
    y = np.arange(len(best))
    colors = ["#8e44ad" if lig in controls else "#2c6fa6" for lig in best["ligand"]]
    ax.hlines(y, 0, best["dg_kcal_mol"], color=colors, linewidth=2.0, alpha=0.75)
    ax.plot(best["dg_kcal_mol"], y, "o", color="none", markeredgewidth=0)
    for yi, (value, color) in enumerate(zip(best["dg_kcal_mol"], colors)):
        ax.plot(value, yi, "o", color=color, markersize=6)
        ax.annotate(f"{value:.2f}", (value, yi), textcoords="offset points",
                    xytext=(-4, 0), ha="right", va="center", fontsize=7.5)
    if controls:
        control_values = best.loc[best["ligand"].isin(controls), "dg_kcal_mol"]
        if not control_values.empty:
            ax.axvline(control_values.min(), color="#8e44ad", linestyle="--", linewidth=1.2,
                       label="best reference control")
            ax.legend(loc="lower left", frameon=False, fontsize=8)
    ax.set_yticks(y, best["ligand"], fontsize=8)
    ax.set_xlabel(r"Best docking score $\Delta G$ (kcal mol$^{-1}$)")
    ax.set_title("Ranked binding affinity by ingredient")
    ax.invert_xaxis()
    return _save(fig, path, dpi)


def score_distributions(ctx: Mapping[str, Any], path: Path, dpi: int = 200) -> Path | None:
    """Violin + box + strip of docking scores per target (and per chemical class)."""
    docking = _get(ctx, "docking_affinity_matrix")
    if docking.empty or "target" not in docking.columns:
        return None
    plt = _plt()
    groups = [g for g in ("target", "class") if g in docking.columns]
    fig, axes = plt.subplots(1, len(groups), figsize=(6.2 * len(groups), 4.2), squeeze=False)
    rng = np.random.default_rng(0)
    for ax, column in zip(axes[0], groups):
        keys = sorted(docking[column].dropna().astype(str).unique())
        data = [
            docking.loc[docking[column].astype(str) == k, "dg_kcal_mol"].dropna().to_numpy()
            for k in keys
        ]
        data = [d for d in data if len(d)]
        keys = [k for k, d in zip(keys, data) if len(d)]
        if not data:
            continue
        parts = ax.violinplot(data, showextrema=False, widths=0.85)
        for body in parts["bodies"]:
            body.set_facecolor("#8fb8d8")
            body.set_alpha(0.45)
        ax.boxplot(data, widths=0.18, showfliers=False,
                   medianprops={"color": "#13293d", "linewidth": 1.4},
                   boxprops={"color": "#13293d"}, whiskerprops={"color": "#13293d"},
                   capprops={"color": "#13293d"})
        for i, values in enumerate(data, start=1):
            jitter = rng.uniform(-0.07, 0.07, size=len(values))
            ax.plot(i + jitter, values, "o", markersize=3.2, color="#1b4965", alpha=0.75)
        ax.set_xticks(range(1, len(keys) + 1), keys, rotation=45, ha="right", fontsize=8)
        ax.set_ylabel(r"$\Delta G$ (kcal mol$^{-1}$)")
        ax.set_title(f"Score distribution by {column}")
    fig.suptitle("Docking score distributions", fontweight="bold")
    fig.tight_layout()
    return _save(fig, path, dpi)


def docking_vs_rescore(ctx: Mapping[str, Any], path: Path, dpi: int = 200) -> Path | None:
    """Docking score vs ML rescore with an OLS fit and a bootstrap 95% band."""
    predictions = _get(ctx, "rescore_predictions")
    if predictions.empty or "observed" not in predictions.columns:
        return None
    plt = _plt()
    x = pd.to_numeric(predictions["observed"], errors="coerce").to_numpy()
    y = pd.to_numeric(predictions["rescore_pred"], errors="coerce").to_numpy()
    sigma = pd.to_numeric(
        predictions.get("rescore_sigma", pd.Series(np.zeros(len(x)))), errors="coerce"
    ).to_numpy()
    mask = np.isfinite(x) & np.isfinite(y)
    x, y, sigma = x[mask], y[mask], sigma[mask]
    if len(x) < 3:
        return None
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    split = predictions.loc[mask, "split"] if "split" in predictions.columns else None
    palette = {"train": "#9fb3c8", "val": "#f0a04b", "test": "#c0392b"}
    if split is not None:
        for label in ("train", "val", "test"):
            sel = (split == label).to_numpy()
            if sel.any():
                ax.errorbar(x[sel], y[sel], yerr=1.96 * sigma[sel], fmt="o", markersize=4.5,
                            elinewidth=0.8, capsize=2, color=palette.get(label, "#333"),
                            alpha=0.85, label=f"{label} (n={int(sel.sum())})")
    else:
        ax.errorbar(x, y, yerr=1.96 * sigma, fmt="o", markersize=4.5, color="#2c6fa6")

    coef = np.polyfit(x, y, 1)
    grid = np.linspace(x.min(), x.max(), 100)
    rng = np.random.default_rng(0)
    draws = np.empty((500, len(grid)))
    for i in range(500):
        idx = rng.integers(0, len(x), size=len(x))
        try:
            draws[i] = np.polyval(np.polyfit(x[idx], y[idx], 1), grid)
        except np.linalg.LinAlgError:  # pragma: no cover
            draws[i] = np.nan
    low, high = np.nanpercentile(draws, [2.5, 97.5], axis=0)
    ax.plot(grid, np.polyval(coef, grid), "-", color="#13293d", linewidth=1.5,
            label=f"OLS fit (slope {coef[0]:.2f})")
    ax.fill_between(grid, low, high, color="#13293d", alpha=0.12, label="bootstrap 95% band")
    lims = [min(x.min(), y.min()), max(x.max(), y.max())]
    ax.plot(lims, lims, ":", color="#777", linewidth=1.0, label="identity")
    ax.set_xlabel(r"Docking score $\Delta G$ (kcal mol$^{-1}$)")
    ax.set_ylabel("ML rescore (same units)")
    ax.set_title("Docking vs AI rescore")
    ax.legend(frameon=False, fontsize=7.5, loc="best")
    return _save(fig, path, dpi)


def admet_profile(ctx: Mapping[str, Any], path: Path, dpi: int = 200) -> Path | None:
    """Multi-panel ADME/T radar plus a toxicity-alert heatmap."""
    admet = _get(ctx, "admet_scorecard")
    if admet.empty:
        return None
    plt = _plt()
    radar_axes = [
        ("Absorption", lambda r: {"High": 1.0, "Moderate": 0.6, "Low": 0.2}
         .get(str(r.get("gi_absorption")), 0.3)),
        ("Lipophilicity\nin window", lambda r: float(np.clip(1.0 - abs(float(r.get("clogp", 0)) - 2.5) / 4.0, 0, 1))),
        ("Polarity\nin window", lambda r: float(np.clip(1.0 - abs(float(r.get("tpsa", 0)) - 75.0) / 90.0, 0, 1))),
        ("Metabolic\nstability", lambda r: 1.0 - 0.33 * sum(
            str(r.get(k)) == "Likely" for k in
            ("cyp3a4_inhibition_risk", "cyp2d6_inhibition_risk", "cyp1a2_inhibition_risk"))),
        ("Genotoxic\nsafety", lambda r: 0.15 if bool(r.get("ames_alert")) else 1.0),
        ("Cardiac\nsafety", lambda r: 0.25 if str(r.get("herg_risk")) == "Likely" else 1.0),
    ]
    labels = [a[0] for a in radar_axes]
    n_axes = len(labels)
    angles = np.linspace(0, 2 * np.pi, n_axes, endpoint=False).tolist()
    angles += angles[:1]

    n = len(admet)
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    fig = plt.figure(figsize=(3.1 * cols, 3.4 * rows + 2.8))
    grid = fig.add_gridspec(rows + 1, cols, height_ratios=[*([1] * rows), 1.15])
    for i, (_, record) in enumerate(admet.iterrows()):
        ax = fig.add_subplot(grid[i // cols, i % cols], polar=True)
        values = [float(np.clip(fn(record), 0, 1)) for _, fn in radar_axes]
        values += values[:1]
        flag = str(record.get("admet_overall_flag", "AMBER"))
        color = FLAG_COLORS.get(flag, "#2c6fa6")
        ax.plot(angles, values, color=color, linewidth=1.6)
        ax.fill(angles, values, color=color, alpha=0.22)
        ax.set_xticks(angles[:-1], labels, fontsize=6.0)
        ax.set_yticks([0.25, 0.5, 0.75, 1.0], ["", "", "", ""])
        ax.set_ylim(0, 1)
        ax.set_title(f"{record.get('ligand')}\n[{flag}]", fontsize=8.5, pad=12)

    endpoints = [
        ("Ames alert", lambda r: 2 if bool(r.get("ames_alert")) else 0),
        ("Carcinogenicity alert", lambda r: 2 if bool(r.get("carcinogenicity_alert")) else 0),
        ("hERG risk", lambda r: 2 if str(r.get("herg_risk")) == "Likely" else 0),
        ("Hepatotox alerts", lambda r: 1 if str(r.get("hepatotoxicity_alerts", "none")) != "none" else 0),
        ("CYP3A4 inhibition", lambda r: 1 if str(r.get("cyp3a4_inhibition_risk")) == "Likely" else 0),
        ("Low GI absorption", lambda r: 1 if str(r.get("gi_absorption")) == "Low" else 0),
    ]
    matrix = np.array([[fn(record) for _, record in admet.iterrows()] for _, fn in endpoints])
    ax = fig.add_subplot(grid[rows, :])
    from matplotlib.colors import ListedColormap

    cmap = ListedColormap([FLAG_COLORS["GREEN"], FLAG_COLORS["AMBER"], FLAG_COLORS["RED"]])
    ax.imshow(matrix, cmap=cmap, vmin=0, vmax=2, aspect="auto")
    ax.set_yticks(range(len(endpoints)), [e[0] for e in endpoints], fontsize=8)
    ax.set_xticks(range(len(admet)), admet["ligand"], rotation=45, ha="right", fontsize=8)
    ax.set_title("Toxicity alert heatmap (green = no alert, amber = caution, red = alert)")
    ax.grid(False)
    fig.suptitle("ADME/T profile and toxicity alerts", fontweight="bold", y=0.995)
    fig.tight_layout()
    return _save(fig, path, dpi)


def redock_rmsd(ctx: Mapping[str, Any], path: Path, dpi: int = 200) -> Path | None:
    """Redocking RMSD distribution against the 2.0 A criterion."""
    redock = _get(ctx, "redocking_validation")
    if redock.empty:
        return None
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0))
    values = pd.to_numeric(redock["best_scored_pose_rmsd_a"], errors="coerce").dropna()
    threshold = float(redock["rmsd_threshold_a"].iloc[0]) if "rmsd_threshold_a" in redock else 2.0
    axes[0].hist(values, bins=max(5, min(20, len(values))), color="#6aa9d8",
                 edgecolor="#13293d", alpha=0.85)
    axes[0].axvline(threshold, color="#c0392b", linestyle="--", linewidth=1.4,
                    label=f"{threshold:g} A criterion")
    axes[0].set_xlabel("Top-pose RMSD to crystal pose (A)")
    axes[0].set_ylabel("Targets")
    axes[0].set_title("Redocking RMSD distribution")
    axes[0].legend(frameon=False, fontsize=8)

    ordered = redock.sort_values("best_scored_pose_rmsd_a")
    colors = ["#2e9e5b" if ok else "#c0392b" for ok in ordered.get("redock_pass", [])]
    axes[1].barh(ordered["target"].astype(str), ordered["best_scored_pose_rmsd_a"],
                 color=colors, alpha=0.9)
    axes[1].axvline(threshold, color="#13293d", linestyle="--", linewidth=1.2)
    axes[1].set_xlabel("RMSD (A)")
    axes[1].set_title("Per-target redocking outcome")
    axes[1].tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    return _save(fig, path, dpi)


def interaction_summary(ctx: Mapping[str, Any], path: Path, dpi: int = 200) -> Path | None:
    """Stacked interaction-type counts per ingredient x target complex."""
    interactions = _get(ctx, "interaction_fingerprints")
    if interactions.empty:
        return None
    plt = _plt()
    kinds = [c for c in ("n_hbonds", "n_hydrophobic", "n_pi_stacking", "n_cation_pi",
                         "n_salt_bridges", "n_metal_contacts") if c in interactions.columns]
    frame = interactions.copy()
    frame["complex"] = frame["ligand"].astype(str) + " / " + frame["target"].astype(str)
    frame = frame.sort_values("n_hbonds", ascending=False).head(28)
    fig, ax = plt.subplots(figsize=(8.2, max(3.0, 0.3 * len(frame) + 1.3)))
    bottom = np.zeros(len(frame))
    palette = ["#2c6fa6", "#f6c667", "#9b6ab5", "#6aa9d8", "#2e9e5b", "#c0392b"]
    for kind, color in zip(kinds, palette):
        values = pd.to_numeric(frame[kind], errors="coerce").fillna(0).to_numpy()
        ax.barh(frame["complex"], values, left=bottom, color=color, alpha=0.9,
                label=kind.removeprefix("n_").replace("_", " "))
        bottom += values
    ax.set_xlabel("Interaction count (best-scored pose)")
    ax.set_title("Binding-site interaction profile")
    ax.tick_params(axis="y", labelsize=7.5)
    ax.legend(frameon=False, fontsize=7.5, ncol=3, loc="lower right")
    fig.tight_layout()
    return _save(fig, path, dpi)


def skin_penetration_map(ctx: Mapping[str, Any], path: Path, dpi: int = 200) -> Path | None:
    """Layered bar chart plus heatmap of predicted distribution across skin depth."""
    penetration = _get(ctx, "skin_penetration")
    if penetration.empty:
        return None
    plt = _plt()
    columns = [c for c in LAYER_COLORS if c in penetration.columns]
    if not columns:
        return None
    frame = penetration.sort_values("pct_papillary_reticular_dermis", ascending=False)
    fig, axes = plt.subplots(
        1, 2, figsize=(12.4, max(3.2, 0.34 * len(frame) + 1.6)),
        gridspec_kw={"width_ratios": [1.25, 1]},
    )
    left = np.zeros(len(frame))
    for column in columns:
        values = pd.to_numeric(frame[column], errors="coerce").fillna(0).to_numpy()
        axes[0].barh(frame["ingredient"].astype(str), values, left=left,
                     color=LAYER_COLORS[column], label=LAYER_LABELS[column], alpha=0.95)
        left += values
    axes[0].set_xlabel("Predicted distribution of applied dose (%)")
    axes[0].set_xlim(0, 100)
    axes[0].set_title("Skin-depth distribution")
    axes[0].tick_params(axis="y", labelsize=8)
    # Keep the legend clear of the bars: a long ingredient list fills the axes.
    axes[0].legend(
        frameon=False, fontsize=7.5, loc="upper center",
        bbox_to_anchor=(0.5, -0.10), ncol=2,
    )

    matrix = frame[columns].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy()
    image = axes[1].imshow(matrix, cmap="YlGnBu", aspect="auto", vmin=0, vmax=100)
    axes[1].set_xticks(range(len(columns)), [LAYER_LABELS[c] for c in columns],
                       rotation=30, ha="right", fontsize=7.5)
    axes[1].set_yticks(range(len(frame)), frame["ingredient"].astype(str), fontsize=8)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            axes[1].text(j, i, f"{matrix[i, j]:.0f}", ha="center", va="center", fontsize=6.5,
                         color="white" if matrix[i, j] > 55 else "#13293d")
    axes[1].grid(False)
    axes[1].set_title("Penetration heatmap (% of applied dose)")
    fig.colorbar(image, ax=axes[1], fraction=0.035, pad=0.02, label="%")
    fig.suptitle("Predicted skin-layer penetration", fontweight="bold")
    fig.tight_layout()
    return _save(fig, path, dpi)


def binding_energy_matrix(ctx: Mapping[str, Any], path: Path, dpi: int = 200) -> Path | None:
    """Ingredient x target binding-energy heatmap annotated with H-bond counts."""
    affinity = _get(ctx, "docking_affinity_matrix")
    if affinity.empty:
        return None
    plt = _plt()
    energy = affinity.pivot_table(index="ligand", columns="target",
                                  values="dg_kcal_mol", aggfunc="min")
    interactions = _get(ctx, "interaction_fingerprints")
    hbonds = (
        interactions.pivot_table(index="ligand", columns="target", values="n_hbonds",
                                 aggfunc="max")
        if not interactions.empty else pd.DataFrame()
    )
    order = energy.min(axis=1).sort_values().index
    energy = energy.loc[order]
    fig, ax = plt.subplots(
        figsize=(1.05 * max(4, energy.shape[1]) + 2.2, 0.42 * max(3, energy.shape[0]) + 2.0)
    )
    image = ax.imshow(energy.to_numpy(dtype=float), cmap="RdYlGn_r", aspect="auto")
    ax.set_xticks(range(energy.shape[1]), energy.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(energy.shape[0]), energy.index, fontsize=8)
    for i, ligand in enumerate(energy.index):
        for j, target in enumerate(energy.columns):
            value = energy.iat[i, j]
            if pd.isna(value):
                ax.text(j, i, "-", ha="center", va="center", fontsize=8, color="#555")
                continue
            label = f"{value:.1f}"
            if not hbonds.empty and ligand in hbonds.index and target in hbonds.columns:
                count = hbonds.at[ligand, target]
                if pd.notna(count):
                    label += f"\nHB {int(count)}"
            ax.text(j, i, label, ha="center", va="center", fontsize=6.6, color="#13293d")
    ax.grid(False)
    ax.set_title(r"Binding energy matrix ($\Delta G$, kcal mol$^{-1}$; HB = H-bond count)")
    fig.colorbar(image, ax=ax, fraction=0.03, pad=0.02,
                 label=r"$\Delta G$ (kcal mol$^{-1}$)")
    fig.tight_layout()
    return _save(fig, path, dpi)


def marker_modulation_panel(ctx: Mapping[str, Any], path: Path, dpi: int = 200) -> Path | None:
    """Forest/grouped-bar panel of predicted marker modulation with 95% intervals."""
    markers = _get(ctx, "marker_predictions")
    if markers.empty:
        return None
    plt = _plt()
    marker_ids = sorted(markers["marker"].unique())
    n = len(marker_ids)
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.7 * cols, 0.3 * markers["ingredient"].nunique() * rows + 2.4 * rows),
                             squeeze=False)
    controls = set(ctx.get("control_ligands", []) or [])
    for idx, marker in enumerate(marker_ids):
        ax = axes[idx // cols][idx % cols]
        block = markers[markers["marker"] == marker].sort_values("predicted_pct_change")
        y = np.arange(len(block))
        colors = ["#8e44ad" if lig in controls else "#2c6fa6"
                  for lig in block["ingredient"]]
        errors = np.vstack(
            [
                (block["predicted_pct_change"] - block["pct_change_ci95_low"]).abs(),
                (block["pct_change_ci95_high"] - block["predicted_pct_change"]).abs(),
            ]
        )
        ax.barh(y, block["predicted_pct_change"], color=colors, alpha=0.85, height=0.6)
        ax.errorbar(block["predicted_pct_change"], y, xerr=errors, fmt="none",
                    ecolor="#13293d", elinewidth=1.0, capsize=2.5)
        ax.axvline(0, color="#444", linewidth=1.0)
        ax.set_yticks(y, block["ingredient"], fontsize=7.5)
        label = block["marker_label"].iloc[0] if "marker_label" in block.columns else marker
        ax.set_title(f"{marker}\n{label}", fontsize=9)
        ax.set_xlabel("Predicted change vs stressed control (%)")
    for idx in range(n, rows * cols):
        axes[idx // cols][idx % cols].axis("off")
    fig.suptitle(
        "Predicted marker modulation (PREDICTED_MODEL - not measured ELISA/DCFDA values)",
        fontweight="bold",
    )
    fig.tight_layout()
    return _save(fig, path, dpi)


# Display column -> internal column, for the renamed scorecard table.
SCORECARD_ALIASES: dict[str, str] = {
    "Ingredient": "ingredient",
    "Irritation Tier": "irritation_tier",
    "DPRA Alert Domain": "dpra_alert_domains",
    "Pre/Pro-Hapten Flag": "pre_pro_hapten_alerts",
    "LLNA Potency Proxy": "llna_potency_proxy",
    "Phototoxicity Alert": "phototoxicity_alert",
    "Chromophore / SMARTS Trigger": "dpra_mechanisms",
    "UV epsilon (if supplied)": "uv_epsilon_l_mol_cm",
    "Overall Safety Flag": "overall_safety_flag",
}


def _safety_frame(ctx: Mapping[str, Any]) -> pd.DataFrame:
    """Return the safety table with internal column names.

    The report bundle carries two views of the same data: ``safety_detail`` (internal
    names) and ``safety_scorecard`` (the specified display names). The figure needs the
    internal names, so the display table is translated when the detail table is absent -
    for instance when the report is rebuilt from CSVs with ``insilico-derm report``.
    """
    detail = _get(ctx, "safety_detail")
    if not detail.empty and "irritation_tier" in detail.columns:
        return detail
    card = _get(ctx, "safety_scorecard")
    if card.empty:
        return card
    if "irritation_tier" in card.columns:
        return card
    return card.rename(columns=SCORECARD_ALIASES)


def safety_alerts_heatmap(ctx: Mapping[str, Any], path: Path, dpi: int = 200) -> Path | None:
    """Multi-panel ingredient x hazard-endpoint heatmap with mechanistic labels."""
    safety = _safety_frame(ctx)
    if safety.empty or "ingredient" not in safety.columns:
        return None
    plt = _plt()
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    def irritation(record: Mapping[str, Any]) -> int:
        return {"LOW_CONCERN": 0, "MODERATE_IRRITATION_ALERT": 1,
                "HIGH_CORROSION_ALERT": 2}.get(str(record.get("irritation_tier")), 0)

    def protein_binding(record: Mapping[str, Any]) -> int:
        domains = str(record.get("dpra_alert_domains", "none"))
        if domains in ("none", "nan", ""):
            return 0
        return 2 if any(d in domains for d in ("acyl_transfer", "sn2_snar")) else 1

    def pro_hapten(record: Mapping[str, Any]) -> int:
        return 1 if str(record.get("pre_pro_hapten_alerts", "none")) not in ("none", "nan", "") else 0

    def llna(record: Mapping[str, Any]) -> int:
        band = str(record.get("llna_potency_proxy", ""))
        return 2 if "Strong" in band else 1 if "Weak" in band else 0

    def photo(record: Mapping[str, Any]) -> int:
        return {"LOW_CONCERN": 0, "MODERATE": 1, "HIGH": 2}.get(
            str(record.get("phototoxicity_alert")), 0
        )

    endpoints = [
        ("Irritation / corrosion", irritation, "irritation_triggers"),
        ("DPRA protein binding", protein_binding, "dpra_mechanisms"),
        ("Pre/pro-hapten", pro_hapten, "pre_pro_hapten_alerts"),
        ("LLNA potency proxy", llna, "llna_potency_proxy"),
        ("Phototoxicity", photo, "phototoxicity_triggers"),
    ]
    # to_dict gives dict[Hashable, Any]; the scorers take Mapping[str, Any], and every column
    # name here is a string, so normalise the keys rather than widening the scorers.
    records: list[dict[str, Any]] = [
        {str(k): v for k, v in row.items()} for row in safety.to_dict("records")
    ]
    matrix = np.asarray(
        [[float(fn(r)) for r in records] for _, fn, _ in endpoints], dtype=float
    )

    fig, ax = plt.subplots(
        figsize=(max(6.0, 0.95 * len(records) + 2.6), 0.9 * len(endpoints) + 2.6)
    )
    cmap = ListedColormap([FLAG_COLORS["GREEN"], FLAG_COLORS["AMBER"], FLAG_COLORS["RED"]])
    ax.imshow(matrix, cmap=cmap, vmin=0, vmax=2, aspect="auto")
    for i, (_, _, label_key) in enumerate(endpoints):
        for j, record in enumerate(records):
            text = str(record.get(label_key, ""))
            if text in ("none", "nan", "", "None"):
                text = "-"
            short = text.split(";")[0].split("[")[0].split("|")[0].strip()[:22]
            ax.text(j, i, short, ha="center", va="center", fontsize=5.8,
                    color="white" if matrix[i, j] > 0 else "#10361f")
    ax.set_yticks(range(len(endpoints)), [e[0] for e in endpoints], fontsize=8.5)
    ax.set_xticks(range(len(records)),
                  [str(r.get("ingredient")) for r in records], rotation=45, ha="right",
                  fontsize=8)
    ax.grid(False)
    ax.set_title("Cosmetic safety alert heatmap (IN_SILICO_ALERT - screening proxy only)")
    ax.legend(
        handles=[
            Patch(facecolor=FLAG_COLORS["GREEN"], label="no alert"),
            Patch(facecolor=FLAG_COLORS["AMBER"], label="caution / weak"),
            Patch(facecolor=FLAG_COLORS["RED"], label="alert / strong"),
        ],
        loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=3, frameon=False, fontsize=8,
    )
    fig.tight_layout()
    return _save(fig, path, dpi)


def chi2_contingency_heatmap(
    ctx: Mapping[str, Any], path: Path, dpi: int = 200
) -> Path | None:
    """Observed counts against expected, with the standardised residual that separates them.

    A chi-square statistic says only that the table departs from independence somewhere. The
    residuals say where, and in which direction, which is the part that can be acted on. Cells
    whose expected count falls below 5 are hatched, because the chi-square approximation does
    not hold for them however large the residual looks.
    """
    residuals = _get(ctx, "chi2_residuals")
    if residuals.empty:
        return None
    required = {"test_name", "row_level", "column_level", "observed", "expected"}
    if not required <= set(residuals.columns):
        return None
    plt = _plt()
    if plt is None:
        return None
    import numpy as np

    tests = list(dict.fromkeys(residuals["test_name"].astype(str)))[:4]
    if not tests:
        return None
    residual_column = next(
        (c for c in ("standardised_residual", "standardized_residual", "pearson_residual")
         if c in residuals.columns),
        None,
    )
    fig, axes = plt.subplots(
        1, len(tests), figsize=(1 + 4.6 * len(tests), 4.6), squeeze=False
    )
    limit = 3.0
    if residual_column is not None:
        finite = residuals[residual_column].replace([np.inf, -np.inf], np.nan).dropna()
        if not finite.empty:
            limit = max(3.0, float(finite.abs().max()))
    mesh = None
    for axis, test in zip(axes[0], tests):
        block = residuals[residuals["test_name"].astype(str) == test]
        pivot_values = residual_column or "observed"
        grid = block.pivot_table(
            index="row_level", columns="column_level", values=pivot_values, aggfunc="first"
        )
        observed = block.pivot_table(
            index="row_level", columns="column_level", values="observed", aggfunc="first"
        ).reindex(index=grid.index, columns=grid.columns)
        expected = block.pivot_table(
            index="row_level", columns="column_level", values="expected", aggfunc="first"
        ).reindex(index=grid.index, columns=grid.columns)
        mesh = axis.imshow(
            grid.to_numpy(dtype=float), cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto"
        )
        axis.set_xticks(range(len(grid.columns)))
        axis.set_xticklabels([str(c) for c in grid.columns], rotation=30, ha="right",
                             fontsize=8)
        axis.set_yticks(range(len(grid.index)))
        axis.set_yticklabels([str(i) for i in grid.index], fontsize=8)
        axis.set_title(str(test), fontsize=9)
        for i in range(len(grid.index)):
            for j in range(len(grid.columns)):
                obs = observed.iat[i, j]
                exp = expected.iat[i, j]
                if obs != obs:  # NaN
                    continue
                axis.text(
                    j, i, f"{int(obs)}\nexp {float(exp):.1f}",
                    ha="center", va="center", fontsize=7,
                    color="black" if abs(float(grid.iat[i, j])) < limit * 0.6 else "white",
                )
                if float(exp) < 5.0:
                    axis.add_patch(
                        plt.Rectangle(
                            (j - 0.5, i - 0.5), 1, 1, fill=False, hatch="///",
                            edgecolor="grey", linewidth=0.0,
                        )
                    )
    if mesh is not None:
        bar = fig.colorbar(mesh, ax=axes[0].tolist(), fraction=0.025, pad=0.02)
        bar.set_label(
            "standardised residual (observed - expected)"
            if residual_column else "observed count",
            fontsize=8,
        )
    fig.suptitle(
        "Categorical associations: observed vs expected counts\n"
        "hatched cells have an expected count below 5, where the chi-square approximation "
        "does not hold",
        fontsize=10,
    )
    return _save(fig, path, dpi)


def surface_film_scorecard_figure(
    ctx: Mapping[str, Any], path: Path, dpi: int = 200
) -> Path | None:
    """Charge density, adsorption and continuity per formulation, with the TEWL band."""
    film = _get(ctx, "surface_film_scorecard")
    if film.empty:
        return None
    plt = _plt()
    if plt is None:
        return None
    columns = [
        c for c in ("charge_density_meq_per_g", "sc_adsorption_index",
                    "film_continuity_index")
        if c in film.columns
    ]
    if not columns:
        return None
    names = [str(n) for n in film.get("formulation", film.index)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    width = 0.8 / len(columns)
    positions = range(len(names))
    for index, column in enumerate(columns):
        axes[0].bar(
            [p + index * width for p in positions],
            film[column].astype(float).tolist(),
            width=width, label=column.replace("_", " "),
        )
    axes[0].set_xticks([p + width * (len(columns) - 1) / 2 for p in positions])
    axes[0].set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    axes[0].set_ylabel("index (0-1) / meq g$^{-1}$")
    axes[0].legend(fontsize=8)
    axes[0].set_title("Film formation indices", fontsize=10)

    low = film.get("tewl_reduction_band_low_pct")
    high = film.get("tewl_reduction_band_high_pct")
    if low is not None and high is not None:
        mid = [(float(a) + float(b)) / 2 for a, b in zip(low, high)]
        err = [[m - float(a) for m, a in zip(mid, low)],
               [float(b) - m for m, b in zip(mid, high)]]
        axes[1].errorbar(mid, list(positions), xerr=err, fmt="o", capsize=4, color="#2b6cb0")
        axes[1].set_yticks(list(positions))
        axes[1].set_yticklabels(names, fontsize=8)
        axes[1].set_xlabel("hypothesised TEWL reduction (%)")
        axes[1].set_title(
            "TEWL hypothesis band\n(ranking hypothesis, not a measurement)", fontsize=10
        )
        axes[1].axvline(0, color="grey", linewidth=0.8)
    else:
        axes[1].axis("off")
    return _save(fig, path, dpi)


def seepage_depth_profile_figure(
    ctx: Mapping[str, Any], path: Path, dpi: int = 200
) -> Path | None:
    """Where the applied dose sits across the five compartments at the end of exposure."""
    seepage = _get(ctx, "seepage_depth_profile")
    if seepage.empty:
        return None
    plt = _plt()
    if plt is None:
        return None
    compartments = [c for c in seepage.columns if c.startswith("pct_")]
    if not compartments:
        return None
    rows = seepage[seepage[compartments].notna().any(axis=1)]
    if rows.empty:
        return None
    names = [str(n) for n in rows.get("ingredient", rows.get("ligand", rows.index))]
    fig, axis = plt.subplots(figsize=(10, max(3.0, 0.45 * len(names) + 1.8)))
    left = [0.0] * len(rows)
    for compartment in compartments:
        values = rows[compartment].astype(float).fillna(0.0).tolist()
        axis.barh(
            names, values, left=left,
            label=compartment.removeprefix("pct_").replace("_", " "),
        )
        left = [a + b for a, b in zip(left, values)]
    axis.set_xlabel("percent of applied dose at end of exposure")
    axis.set_title(
        "Seepage depth profile (PREDICTED_SEEPAGE_MODEL)\n"
        "compartment model, not a Franz-cell measurement", fontsize=10
    )
    axis.legend(fontsize=8, ncol=2)
    return _save(fig, path, dpi)


FIGURE_BUILDERS: dict[str, Callable[..., Path | None]] = {
    "ranked_affinity": ranked_affinity,
    "score_distributions": score_distributions,
    "docking_vs_rescore": docking_vs_rescore,
    "admet_profile": admet_profile,
    "redock_rmsd": redock_rmsd,
    "interaction_summary": interaction_summary,
    "skin_penetration_map": skin_penetration_map,
    "binding_energy_matrix": binding_energy_matrix,
    "marker_modulation_panel": marker_modulation_panel,
    "safety_alerts_heatmap": safety_alerts_heatmap,
    "chi2_contingency_heatmap": chi2_contingency_heatmap,
    "surface_film_scorecard": surface_film_scorecard_figure,
    "seepage_depth_profile": seepage_depth_profile_figure,
}


def render_figures(
    context: Mapping[str, Any],
    out_dir: str | Path,
    *,
    fmt: str = "png",
    dpi: int = 200,
    only: Mapping[str, Any] | None = None,
) -> dict[str, Path]:
    """Render every figure whose data are available. Missing data are skipped, not faked."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for name, builder in FIGURE_BUILDERS.items():
        if only is not None and name not in only:
            continue
        path = out_dir / f"{name}.{fmt}"
        try:
            result = builder(context, path, dpi)
        except Exception as exc:  # pragma: no cover - a figure must never kill a run
            LOG.warning("figure %s failed: %s", name, exc)
            continue
        if result is not None:
            written[name] = result
    LOG.info("rendered %d figure(s) into %s", len(written), out_dir)
    return written
