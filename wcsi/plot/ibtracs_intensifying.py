from itertools import pairwise

from matplotlib.lines import Line2D
from matplotlib.patches import (
    PathPatch,
    Patch,
    Rectangle,
)
from matplotlib.path import Path as MplPath
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from wcsi.summary import filters
from wcsi.plot.trackplot import natures as TRACK_NATURES
from wcsi.scripts.ibtracs_intensifying import MIN_CONSECUTIVE_POINTS


SANKEY_STAGE_SPACING = 0.62
SANKEY_NODE_ORDERS = {
    "Total": ["All tracks"],
    "Data": [
        "<1 Day TC-like\nwith valid wind",
        "<1 Day TC-like",
        "Remaining",
    ],
    "Classification": [
        "Not intensifying",
        "TC-like and flat",
        "TC-like and intensifying",
        "Tropical and intensifying",
    ],
    "Category": [f"{category}~" for category in range(-1, 6)]
    + [str(category) for category in range(-1, 6)],
}
SANKEY_CATEGORY_LABEL = "Cat {category}"
SANKEY_CATEGORY_LABEL_OVERRIDES = {"-1": "TD", "0": "TS"}
SANKEY_NATURE_ORDER = ("TS", "MX", "NR", "DS", "SS", "ET")
SANKEY_LABEL_FONTSIZE = 7
SANKEY_MAX_NODE_GAP = 0.032
SANKEY_CLASSIFICATION_NODE_GAP = 0.055
SANKEY_CATEGORY_GROUP_GAP = 0.05
SANKEY_STAGE_GAP_BUDGET = 0.32
SANKEY_FLOW_HEIGHT = 0.68
SANKEY_MIN_NODE_HEIGHT = 0.02
SANKEY_WCSI_LEGEND_X = 0.34
SANKEY_LEGEND_Y = -0.1
WCSI_ALPHA = 1.0
NON_WCSI_ALPHA = 0.7


def main(summary, start_years=(1979, 2007)):
    """Build the 1979 and 2007 Sankeys."""
    return (
        plot_summary(filters.year(summary, start_year=start_year))
        for start_year in start_years
    )


def plot_summary(summary):
    """Plot a proportional Sankey of the classification decisions."""
    data = prepare_plot_data(summary)
    nature_colors = nature_color_map(data.ibtracs_nature.unique())

    orders = SANKEY_NODE_ORDERS
    stages = list(SANKEY_NODE_ORDERS.keys())
    positions, scale = sankey_positions(data, stages, orders)

    fig, ax = plt.subplots(figsize=(8, 6.5))
    fig.subplots_adjust(bottom=0.18)
    for left, right in pairwise(stages):
        draw_sankey_links(
            ax, data, left, right, positions, scale, nature_colors, orders
        )
    draw_sankey_nodes(
        ax,
        data,
        orders,
        positions,
        nature_colors,
    )
    add_sankey_legends(ax, nature_colors)

    top = max(position[2] for position in positions.values())
    bottom = min(position[1] for position in positions.values())
    title_y = top + 0.035
    stage_x = sankey_stage_positions(stages)
    for x, stage in zip(stage_x, stages, strict=True):
        ax.text(x, title_y, stage, ha="center", va="bottom", fontsize=7, weight="bold")
    ax.set(
        xlim=(-0.08, stage_x[-1] + 0.45),
        ylim=(bottom - 0.015, title_y + 0.015),
    )
    ax.axis("off")
    return fig


def prepare_plot_data(summary):
    """Create the common hierarchy used by both classification figures."""
    data = summary.copy()
    data["ibtracs_category"] = data.ibtracs_category.fillna(-1).astype(int)
    data["Total"] = "All tracks"

    data["Data"] = pd.NA
    ineligible_nature = data.nature_run_npoints < MIN_CONSECUTIVE_POINTS
    ineligible_nature_wind = data.nature_wind_run_npoints < MIN_CONSECUTIVE_POINTS
    data.loc[ineligible_nature, "Data"] = "<1 Day TC-like"
    data.loc[~ineligible_nature & ineligible_nature_wind, "Data"] = (
        "<1 Day TC-like\nwith valid wind"
    )
    data.loc[~ineligible_nature & ~ineligible_nature_wind, "Data"] = "Remaining"

    data["Classification"] = pd.NA
    assigned = ineligible_nature_wind
    for condition, label in [
        ("istc", "Tropical and intensifying"),
        ("istclike", "TC-like and intensifying"),
        ("istclike_flat", "TC-like and flat"),
    ]:
        condition = ~assigned & data[condition]
        data.loc[condition, "Classification"] = label
        assigned = assigned | condition

    data["Category"] = ""
    data["Category"] = np.where(assigned, data.ibtracs_category, "")

    condition = ~assigned & ~ineligible_nature_wind
    data.loc[condition, "Classification"] = "Not intensifying"
    data.loc[condition, "Category"] = (
        data.loc[condition, "ibtracs_category"].astype(int).astype(str)
    ) + "~"

    return data


def nature_color_map(natures):
    mapping = TRACK_NATURES["ibtracs"]
    present = set(natures)
    colors = {
        nature: mapping[nature][1]
        for nature in SANKEY_NATURE_ORDER
        if nature in present
    }
    colors.update(
        {nature: "#666666" for nature in sorted(present - set(SANKEY_NATURE_ORDER))}
    )
    return colors


def category_sort_key(label):
    value = label.removeprefix("Cat ")
    return (value == "Unknown", float(value) if value != "Unknown" else np.inf)


def category_bottom_to_top_key(label):
    """Put unknown categories lowest and stronger categories progressively higher."""
    value = label.removeprefix("Cat ")
    return (value != "Unknown", float(value) if value != "Unknown" else -np.inf)


def sankey_category_bottom_to_top_key(label):
    """Order separate not-intensifying and combined-other category groups."""
    group, category = label.split(":", maxsplit=1)
    return (group == "other", *category_bottom_to_top_key(category))


def sankey_node_label(label):
    """Translate an internal branch value to independently configurable text."""
    if label.endswith("~"):
        return sankey_category_label(SANKEY_CATEGORY_LABEL, label.removesuffix("~"))
    if label in SANKEY_NODE_ORDERS["Category"]:
        return sankey_category_label(SANKEY_CATEGORY_LABEL, label)
    return label


def sankey_category_label(template, category):
    """Format a category label, applying configured whole-label overrides."""
    return SANKEY_CATEGORY_LABEL_OVERRIDES.get(
        category, template.format(category=category)
    )


def sankey_stage_positions(stages):
    """Return equally spaced horizontal stage positions."""
    return [index * SANKEY_STAGE_SPACING for index in range(len(stages))]


def sankey_positions(data, stages, orders):
    minimum_height = SANKEY_MIN_NODE_HEIGHT
    available_height = 0.90
    stage_gaps = {
        stage: min(
            (
                SANKEY_CLASSIFICATION_NODE_GAP
                if stage == "Classification"
                else SANKEY_MAX_NODE_GAP
            ),
            SANKEY_STAGE_GAP_BUDGET / max(1, len(orders[stage]) - 1),
        )
        for stage in stages
    }

    # Find one common scale so ribbon widths stay comparable across every stage,
    # including stages containing many duplicated path-specific nodes.
    scale = SANKEY_FLOW_HEIGHT / len(data)
    while True:
        required = []
        for stage in stages:
            counts = data[stage].value_counts()
            heights = [max(count * scale, minimum_height) for count in counts]
            required.append(sum(heights) + stage_gaps[stage] * max(0, len(heights) - 1))
        if max(required, default=0) <= available_height:
            break
        scale *= 0.96

    positions = {}
    for x, stage in zip(sankey_stage_positions(stages), stages, strict=True):
        gap = stage_gaps[stage]
        counts = data[stage].value_counts()
        labels = [label for label in orders[stage] if label in counts]
        node_heights = {
            label: max(counts[label] * scale, minimum_height) for label in labels
        }
        height = sum(node_heights.values()) + gap * (len(labels) - 1)
        y = 1 - height
        for label in labels:
            node_height = node_heights[label]
            positions[(stage, label)] = (
                x,
                y,
                y + node_height,
            )
            y += node_height + gap

    if "Classification" in stages and "Category" in stages:
        category_keys = [key for key in positions if key[0] == "Category"]
        not_intensifying = [key for key in category_keys if key[1].endswith("~")]
        other_classifications = [
            key for key in category_keys if not key[1].endswith("~")
        ]

        def shift_nodes(keys, distance):
            for key in keys:
                x, bottom, top = positions[key]
                positions[key] = (x, bottom + distance, top + distance)

        def align_group_top(category_group, classification):
            source = ("Classification", classification)
            if not category_group or source not in positions:
                return None
            category_top = max(positions[key][2] for key in category_group)
            shift_nodes(category_group, positions[source][2] - category_top)
            return source

        align_group_top(other_classifications, "Tropical and intensifying")
        not_intensifying_source = align_group_top(not_intensifying, "Not intensifying")

        if other_classifications and not_intensifying_source is not None:
            upper_bottom = min(positions[key][1] for key in other_classifications)
            lower_top = max(positions[key][2] for key in not_intensifying)
            missing_gap = SANKEY_CATEGORY_GROUP_GAP - (upper_bottom - lower_top)
            if missing_gap > 0:
                shift_nodes([not_intensifying_source, *not_intensifying], -missing_gap)
    return positions, scale


def draw_sankey_links(ax, data, left, right, positions, scale, colors, orders):
    """Draw proportional ribbons between two adjacent Sankey stages.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes on which the ribbons are drawn.
    data : pandas.DataFrame
        One row per track. It must contain the columns named by ``left`` and
        ``right``, together with ``WCSI`` and ``ibtracs_nature``. Rows missing
        either stage value are excluded. Remaining rows are grouped by source
        node, target node, WCSI classification, and IBTrACS nature; each group
        becomes one ribbon.
    left : str
        Name of the source-stage column in ``data`` and source-stage key in
        ``orders``. Its non-null values must identify nodes in ``positions``.
    right : str
        Name of the target-stage column in ``data`` and target-stage key in
        ``orders``. Its non-null values must identify nodes in ``positions``.
    positions : mapping
        Maps ``(stage, label)`` pairs to ``(x, bottom, top)`` coordinates in
        axes data units. The source and target x coordinates define each
        ribbon's endpoints, while the vertical bounds initialise its stacking
        offsets within each node.
    scale : float
        Height in axes data units assigned to one track. A grouped flow of
        ``count`` tracks is drawn with height ``count * scale``.
    colors : mapping of str to matplotlib colour
        Maps every grouped ``ibtracs_nature`` value to its ribbon colour.
        Iteration order, reversed internally, determines nature stacking order
        within otherwise identical WCSI groups.
    orders : mapping of str to sequence
        Maps each stage name to its ordered node labels. ``orders[left]`` and
        ``orders[right]`` determine how ribbons are stacked at their source and
        target ends, respectively.

    Notes
    -----
    The function mutates ``ax`` and returns ``None``. Non-WCSI ribbons are
    stacked before WCSI ribbons and use ``NON_WCSI_ALPHA``; WCSI ribbons use
    ``WCSI_ALPHA``. If no row connects the two stages, nothing is drawn.
    """
    subset = data.dropna(subset=[left, right])
    if subset.empty:
        return
    flows = (
        subset.groupby([left, right, "WCSI", "ibtracs_nature"], observed=True)
        .size()
        .rename("count")
        .reset_index()
    )
    left_counts = data[left].value_counts()
    right_counts = data[right].value_counts()
    left_offset = {
        key: value[1] + ((value[2] - value[1]) - left_counts[key[1]] * scale) / 2
        for key, value in positions.items()
        if key[0] == left
    }
    right_offset = {
        key: value[1] + ((value[2] - value[1]) - right_counts[key[1]] * scale) / 2
        for key, value in positions.items()
        if key[0] == right
    }
    flows["source_order"] = flows[left].map(
        {label: n for n, label in enumerate(orders[left])}
    )
    flows["target_order"] = flows[right].map(
        {label: n for n, label in enumerate(orders[right])}
    )
    flows["wcsi_order"] = flows.WCSI.map({False: 0, True: 1})
    flows["nature_order"] = flows.ibtracs_nature.map(
        {nature: n for n, nature in enumerate(reversed(colors))}
    )
    source_y = {}
    source_sorted = flows.sort_values(
        ["source_order", "target_order", "wcsi_order", "nature_order"]
    )
    for row in source_sorted.itertuples(index=True):
        key = (left, getattr(row, left))
        source_y[row.Index] = left_offset[key]
        left_offset[key] += row.count * scale

    target_y = {}
    target_sorted = flows.sort_values(
        ["target_order", "source_order", "wcsi_order", "nature_order"]
    )
    for row in target_sorted.itertuples(index=True):
        key = (right, getattr(row, right))
        target_y[row.Index] = right_offset[key]
        right_offset[key] += row.count * scale

    for row in flows.itertuples(index=True):
        source = getattr(row, left)
        target = getattr(row, right)
        nature = row.ibtracs_nature
        wcsi_class = row.WCSI
        height = row.count * scale
        source_key = (left, source)
        target_key = (right, target)
        y0 = source_y[row.Index]
        y1 = target_y[row.Index]
        add_ribbon(
            ax,
            positions[source_key][0] + 0.035,
            positions[target_key][0] - 0.035,
            y0,
            y1,
            height,
            colors[nature],
            WCSI_ALPHA if wcsi_class else NON_WCSI_ALPHA,
        )


def add_ribbon(ax, x0, x1, y0, y1, height, color, alpha):
    control = (x1 - x0) * 0.45
    vertices = [
        (x0, y0),
        (x0 + control, y0),
        (x1 - control, y1),
        (x1, y1),
        (x1, y1 + height),
        (x1 - control, y1 + height),
        (x0 + control, y0 + height),
        (x0, y0 + height),
        (x0, y0),
    ]
    codes = [
        MplPath.MOVETO,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.LINETO,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CLOSEPOLY,
    ]
    ax.add_patch(PathPatch(MplPath(vertices, codes), color=color, alpha=alpha, lw=0))


def draw_sankey_nodes(ax, data, orders, positions, colors):
    """Draw the stacked rectangles and labels for every Sankey node.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes on which the node rectangles, outlines, and text are drawn.
    data : pandas.DataFrame
        One row per track. It must contain a column for every name in
        ``stages``, plus ``WCSI`` and ``ibtracs_nature``. Stage-column values
        identify the node occupied by each row. ``WCSI`` controls segment
        opacity and ``ibtracs_nature`` controls segment colour.
    orders : mapping of str to sequence
        Stage-column names in left-to-right display order. For each stage, the node
        labels in drawing/stacking order. Labels that have no entry in ``positions`` are
        skipped.
    positions : mapping
        Maps ``(stage, label)`` pairs to ``(x, bottom, top)`` coordinates in
        axes data units. These coordinates determine each node's horizontal
        position and vertical extent.
    colors : mapping of str to matplotlib colour
        Maps every ``ibtracs_nature`` value present in a drawn node to its
        colour. Iteration order controls the vertical nature stacking order;
        this function reverses it so the first colour appears at the top.

    Notes
    -----
    The function mutates ``ax`` and returns ``None``. Within each node,
    non-WCSI segments are stacked below WCSI segments, while the rectangle
    heights remain proportional to their row counts.
    """
    width = 0.07
    for stage in orders:
        for label in orders[stage]:
            key = (stage, label)
            if key not in positions:
                continue
            x, bottom, top = positions[key]
            node_data = data[data[stage] == label]
            y = bottom
            node_scale = (top - bottom) / len(node_data)
            counts = node_data.groupby(["WCSI", "ibtracs_nature"], observed=True).size()
            for wcsi_class in (False, True):
                # Nodes are drawn bottom-up, so reverse the legend order to place
                # Tropical (the first legend entry) at the top of each stack.
                for nature in reversed(colors):
                    count = counts.get((wcsi_class, nature), 0)
                    if not count:
                        continue
                    height = count * node_scale
                    ax.add_patch(
                        Rectangle(
                            (x - width / 2, y),
                            width,
                            height,
                            facecolor=colors[nature],
                            alpha=WCSI_ALPHA if wcsi_class else NON_WCSI_ALPHA,
                            edgecolor="none",
                            zorder=3,
                        )
                    )
                    y += height
            ax.add_patch(
                Rectangle(
                    (x - width / 2, bottom),
                    width,
                    top - bottom,
                    fill=False,
                    edgecolor="#333333",
                    linewidth=0.6,
                    zorder=4,
                )
            )

            label = sankey_node_label(label)
            ax.text(
                x + 0.055,
                (bottom + top) / 2,
                f"{label}\n{len(node_data):,}",
                ha="left",
                va="center",
                fontsize=SANKEY_LABEL_FONTSIZE,
                linespacing=1.0,
                zorder=5,
            )


def add_sankey_legends(ax, colors):
    mapping = TRACK_NATURES["ibtracs"]
    nature_handles = [
        Patch(
            color=color,
            label=mapping.get(nature, ("Unrecorded",))[0],
        )
        for nature, color in colors.items()
    ]
    nature_legend = ax.legend(
        handles=nature_handles,
        title="IBTrACS nature",
        ncols=2,
        loc="lower left",
        bbox_to_anchor=(0, SANKEY_LEGEND_Y),
        frameon=True,
        fancybox=False,
        facecolor="white",
        edgecolor="#777777",
        framealpha=1,
        fontsize=7,
        title_fontsize=8,
    )
    ax.add_artist(nature_legend)
    ax.legend(
        handles=[
            Line2D([0], [0], color="#555555", lw=6, alpha=WCSI_ALPHA, label="WCSI"),
            Line2D(
                [0],
                [0],
                color="#555555",
                lw=6,
                alpha=NON_WCSI_ALPHA,
                label="Not WCSI",
            ),
        ],
        title="ERA5 classification",
        loc="lower left",
        bbox_to_anchor=(SANKEY_WCSI_LEGEND_X, SANKEY_LEGEND_Y),
        frameon=True,
        fancybox=False,
        facecolor="white",
        edgecolor="#777777",
        framealpha=1,
        fontsize=7,
        title_fontsize=8,
    )
