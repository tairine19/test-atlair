import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

# ----------------------------------------------------
# Streamlit page setup
# ----------------------------------------------------
st.set_page_config(
    page_title="Inside Airbnb Rio Dashboard",
    page_icon="🏠",
    layout="wide"
)

alt.data_transformers.disable_max_rows()

st.title("Inside Airbnb Rio de Janeiro Dashboard")

st.write(
    """
    This dashboard explores Airbnb listings in Rio de Janeiro using price, location,
    room type, ratings, and estimated revenue. Use the sidebar filters to narrow the
    data, then click a neighborhood in the linked bar chart to explore where those
    listings are located.
    """
)

# ----------------------------------------------------
# Load and clean data
# ----------------------------------------------------
@st.cache_data
def load_data():
    possible_paths = ["listings(1).csv", "listings.csv"]
    df = None

    for path in possible_paths:
        try:
            df = pd.read_csv(path)
            break
        except FileNotFoundError:
            continue

    if df is None:
        return pd.DataFrame()

    # Standardize neighborhood column
    if "neighbourhood_cleansed" not in df.columns and "neighbourhood" in df.columns:
        df["neighbourhood_cleansed"] = df["neighbourhood"]

    # Make sure there is an ID column for counting
    if "id" not in df.columns:
        df["id"] = np.arange(len(df))

    # Clean price column
    if "price" in df.columns:
        df["price"] = (
            df["price"]
            .astype(str)
            .str.replace("$", "", regex=False)
            .str.replace(",", "", regex=False)
        )
        df["price"] = pd.to_numeric(df["price"], errors="coerce")

    required_cols = [
        "neighbourhood_cleansed",
        "room_type",
        "price",
        "latitude",
        "longitude"
    ]

    for col in required_cols:
        if col not in df.columns:
            st.error(f"Missing required column: {col}")
            st.stop()

    df = df.dropna(subset=required_cols)
    df = df[df["price"] > 0]

    # Optional numeric columns
    optional_numeric_cols = [
        "review_scores_rating",
        "availability_365",
        "number_of_reviews",
        "reviews_per_month",
        "estimated_revenue_l365d",
        "estimated_occupancy_l365d",
        "accommodates",
        "bedrooms",
        "beds"
    ]

    for col in optional_numeric_cols:
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


df = load_data()

if df.empty:
    st.warning(
        "Place listings(1).csv or listings.csv in the same folder as app.py."
    )
    st.stop()

# ----------------------------------------------------
# Sidebar filters
# ----------------------------------------------------
st.sidebar.header("Dashboard Filters")

room_types = sorted(df["room_type"].dropna().unique())

selected_room_types = st.sidebar.multiselect(
    "Room type",
    options=room_types,
    default=room_types
)

neighborhoods = sorted(df["neighbourhood_cleansed"].dropna().unique())

selected_neighborhoods = st.sidebar.multiselect(
    "Neighborhood",
    options=neighborhoods,
    default=neighborhoods
)

# Use 1st and 99th percentile to avoid extreme outlier distortion
price_min = int(np.floor(df["price"].quantile(0.01)))
price_max = int(np.ceil(df["price"].quantile(0.99)))

selected_price = st.sidebar.slider(
    "Price range",
    min_value=max(0, price_min),
    max_value=max(price_max, 1),
    value=(max(0, price_min), price_max)
)

top_n = st.sidebar.slider(
    "Number of neighborhoods shown",
    min_value=5,
    max_value=30,
    value=10
)

# Apply sidebar filters
filtered = df[
    (df["room_type"].isin(selected_room_types)) &
    (df["neighbourhood_cleansed"].isin(selected_neighborhoods)) &
    (df["price"].between(selected_price[0], selected_price[1]))
].copy()

if filtered.empty:
    st.warning("No listings match the current filters. Try widening the filters.")
    st.stop()

# ----------------------------------------------------
# KPI cards
# ----------------------------------------------------
total_listings = len(filtered)
median_price = filtered["price"].median()
avg_rating = filtered["review_scores_rating"].mean()
median_availability = filtered["availability_365"].median()
total_revenue = filtered["estimated_revenue_l365d"].sum(skipna=True)

c1, c2, c3, c4, c5 = st.columns(5)

c1.metric("Listings", f"{total_listings:,}")
c2.metric("Median Price", f"${median_price:,.0f}")

if not np.isnan(avg_rating):
    c3.metric("Average Rating", f"{avg_rating:.2f}")
else:
    c3.metric("Average Rating", "N/A")

if not np.isnan(median_availability):
    c4.metric("Median Availability", f"{median_availability:.0f} days")
else:
    c4.metric("Median Availability", "N/A")

if total_revenue > 0:
    c5.metric("Estimated Annual Revenue", f"${total_revenue:,.0f}")
else:
    c5.metric("Estimated Annual Revenue", "N/A")

st.divider()

# ----------------------------------------------------
# Neighborhood summary data
# ----------------------------------------------------
neighborhood_summary = (
    filtered
    .groupby("neighbourhood_cleansed", as_index=False)
    .agg(
        listings=("id", "count"),
        average_price=("price", "mean"),
        average_rating=("review_scores_rating", "mean"),
        estimated_revenue=("estimated_revenue_l365d", "sum")
    )
)

if neighborhood_summary.empty:
    st.warning("No neighborhoods are available for the current filters.")
    st.stop()

# ----------------------------------------------------
# 1. Linked Neighborhood Exploration
# ----------------------------------------------------
st.header("1. Linked Neighborhood Exploration")

st.write(
    """
    Click a neighborhood in the bar chart. The geographic chart updates to show
    where listings in that neighborhood are concentrated.
    """
)

metric_options = {
    "Average price": "average_price",
    "Listing count": "listings",
    "Estimated annual revenue": "estimated_revenue"
}

selected_metric_label = st.selectbox(
    "Choose the bar chart metric",
    options=list(metric_options.keys()),
    index=0
)

selected_metric = metric_options[selected_metric_label]

top_neighborhoods = (
    neighborhood_summary
    .sort_values(selected_metric, ascending=False)
    .head(top_n)
)

# Sample point data so the map stays fast
point_sample_size = min(7000, len(filtered))

if len(filtered) > point_sample_size:
    point_data = filtered.sample(point_sample_size, random_state=7)
else:
    point_data = filtered.copy()

# Make sure selected top neighborhoods are represented in the geographic chart
top_neighborhood_points = filtered[
    filtered["neighbourhood_cleansed"].isin(top_neighborhoods["neighbourhood_cleansed"])
]

if len(top_neighborhood_points) > 0:
    top_neighborhood_points = top_neighborhood_points.sample(
        min(3000, len(top_neighborhood_points)),
        random_state=11
    )

point_data = pd.concat([point_data, top_neighborhood_points], ignore_index=True)
point_data = point_data.drop_duplicates(subset=["id"], keep="first")

neighborhood_click = alt.selection_point(
    fields=["neighbourhood_cleansed"],
    empty=True,
    name="NeighborhoodBarSelection"
)

bar_chart = (
    alt.Chart(top_neighborhoods)
    .mark_bar()
    .encode(
        y=alt.Y(
            "neighbourhood_cleansed:N",
            sort="-x",
            title="Neighborhood"
        ),
        x=alt.X(
            f"{selected_metric}:Q",
            title=selected_metric_label
        ),
        color=alt.condition(
            neighborhood_click,
            alt.Color(f"{selected_metric}:Q", title=selected_metric_label),
            alt.value("lightgray")
        ),
        tooltip=[
            alt.Tooltip("neighbourhood_cleansed:N", title="Neighborhood"),
            alt.Tooltip("listings:Q", title="Listings", format=","),
            alt.Tooltip("average_price:Q", title="Average Price", format="$,.0f"),
            alt.Tooltip("average_rating:Q", title="Average Rating", format=".2f"),
            alt.Tooltip("estimated_revenue:Q", title="Estimated Revenue", format="$,.0f")
        ]
    )
    .add_params(neighborhood_click)
    .properties(
        title=f"Top {top_n} Neighborhoods by {selected_metric_label}",
        width=390,
        height=360
    )
)

geo_chart = (
    alt.Chart(point_data)
    .mark_circle(opacity=0.35, size=22)
    .encode(
        x=alt.X("longitude:Q", title="Longitude"),
        y=alt.Y("latitude:Q", title="Latitude"),
        color=alt.Color("room_type:N", title="Room Type"),
        tooltip=[
            alt.Tooltip("neighbourhood_cleansed:N", title="Neighborhood"),
            alt.Tooltip("room_type:N", title="Room Type"),
            alt.Tooltip("price:Q", title="Price", format="$,.0f"),
            alt.Tooltip("review_scores_rating:Q", title="Rating", format=".2f"),
            alt.Tooltip("availability_365:Q", title="Availability", format=".0f")
        ]
    )
    .transform_filter(neighborhood_click)
    .interactive()
    .properties(
        title="Geographic Concentration of Selected Listings",
        width=760,
        height=360
    )
)

linked_chart = alt.hconcat(bar_chart, geo_chart).resolve_scale(
    color="independent"
)

st.altair_chart(linked_chart, width="stretch")

# ----------------------------------------------------
# 2. Price Distribution by Room Type
# ----------------------------------------------------
st.header("2. Price Distribution by Room Type")

st.write(
    """
    This histogram shows how prices are distributed across room types. Hover over
    a bar to highlight that room type while keeping the other room types visible
    for comparison.
    """
)

room_type_hover = alt.selection_point(
    fields=["room_type"],
    on="pointerover",
    empty=True,
    clear="pointerout",
    name="RoomTypeHover"
)

histogram = (
    alt.Chart(filtered)
    .mark_bar()
    .encode(
        x=alt.X(
            "price:Q",
            bin=alt.Bin(maxbins=45),
            title="Price"
        ),
        y=alt.Y(
            "count():Q",
            title="Number of Listings"
        ),
        color=alt.Color(
            "room_type:N",
            title="Room Type"
        ),
        opacity=alt.condition(
            room_type_hover,
            alt.value(0.9),
            alt.value(0.15)
        ),
        tooltip=[
            alt.Tooltip("room_type:N", title="Room Type"),
            alt.Tooltip("count():Q", title="Listings", format=",")
        ]
    )
    .add_params(room_type_hover)
    .properties(height=380)
    .interactive()
)

st.altair_chart(histogram, width="stretch")

# ----------------------------------------------------
# 3. Neighborhood Price, Rating, and Listing Volume
# ----------------------------------------------------
st.header("3. Neighborhood Price, Rating, and Listing Volume")

st.write(
    """
    Each point represents a neighborhood. The x-axis shows average price, the y-axis
    shows average review score, and the point size shows how many listings are in
    that neighborhood.
    """
)

summary_top = (
    neighborhood_summary
    .sort_values("listings", ascending=False)
    .head(20)
)

neighborhood_scatter = (
    alt.Chart(summary_top)
    .mark_circle(opacity=0.8)
    .encode(
        x=alt.X(
            "average_price:Q",
            title="Average Neighborhood Price",
            scale=alt.Scale(zero=False)
        ),
        y=alt.Y(
            "average_rating:Q",
            title="Average Review Score",
            scale=alt.Scale(zero=False)
        ),
        size=alt.Size(
            "listings:Q",
            title="Listing Count",
            scale=alt.Scale(range=[80, 900])
        ),
        color=alt.Color(
            "estimated_revenue:Q",
            title="Estimated Revenue"
        ),
        tooltip=[
            alt.Tooltip("neighbourhood_cleansed:N", title="Neighborhood"),
            alt.Tooltip("listings:Q", title="Listings", format=","),
            alt.Tooltip("average_price:Q", title="Average Price", format="$,.0f"),
            alt.Tooltip("average_rating:Q", title="Average Rating", format=".2f"),
            alt.Tooltip("estimated_revenue:Q", title="Estimated Revenue", format="$,.0f")
        ]
    )
    .properties(height=430)
    .interactive()
)

labels = (
    alt.Chart(summary_top)
    .mark_text(
        align="left",
        baseline="middle",
        dx=7,
        fontSize=11
    )
    .encode(
        x="average_price:Q",
        y="average_rating:Q",
        text="neighbourhood_cleansed:N"
    )
)

st.altair_chart(neighborhood_scatter + labels, width="stretch")