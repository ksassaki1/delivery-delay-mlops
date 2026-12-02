from contextlib import contextmanager
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from pyspark.sql import DataFrame, SparkSession, functions as F

from .config import BUSINESS_TIMEZONE, business_midnight
from .storage import atomic_output


@contextmanager
def local_spark():
    spark = (
        SparkSession.builder.master("local[2]")
        .appName("delivery-delay-mlops")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    try:
        yield spark
    finally:
        spark.stop()


def point_in_time_features(orders: DataFrame, scoring_date: date | None = None) -> DataFrame:
    if scoring_date is not None:
        end_of_day = F.lit(business_midnight(scoring_date + timedelta(days=1)))
        orders = orders.where(F.col("confirmed_at") < end_of_day).withColumn(
            "delivered_at", F.when(F.col("delivered_at") < end_of_day, F.col("delivered_at"))
        )

    query = Path(__file__).with_name("point_in_time.sql").read_text(encoding="utf-8")
    features = orders.sparkSession.sql(query, args={"business_timezone": BUSINESS_TIMEZONE}, orders=orders)
    if scoring_date is not None:
        features = features.where(F.col("order_date") == F.lit(scoring_date))
    return features


def feature_frame(orders_path: Path, scoring_date: date | None = None) -> pd.DataFrame:
    table = pq.read_table(orders_path)
    with local_spark() as spark:
        orders = spark.createDataFrame(table)
        features = point_in_time_features(orders, scoring_date)
        if scoring_date is None:
            labels = orders.select(
                "order_id", "delivered_at", (F.col("delivered_at") > F.col("promised_at")).cast("int").alias("is_late")
            )
            features = features.join(labels, on="order_id")
        result = features.toPandas()

    for column in ("confirmed_at", "promised_at", "delivered_at"):
        if column in result:
            result[column] = pd.to_datetime(result[column], utc=True)
    return result.sort_values(["confirmed_at", "order_id"], ignore_index=True)


def export_features(orders_path: Path, features_path: Path) -> int:
    features = feature_frame(orders_path)
    with atomic_output(features_path) as output:
        features.to_parquet(output, index=False, coerce_timestamps="us")
    return len(features)
