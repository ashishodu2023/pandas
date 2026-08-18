from __future__ import annotations

import json
import struct

import pytest

import pandas as pd
from pandas import DataFrame
import pandas._testing as tm

from pandas.io.kafka import (
    InMemoryKafkaClient,
    KafkaPythonClient,
    _normalize_kafka_options,
    _resolve_client,
    get_memory_client,
    read_kafka,
    reset_memory_client,
    to_kafka,
)


@pytest.fixture
def client() -> InMemoryKafkaClient:
    return InMemoryKafkaClient()


@pytest.fixture
def sample_df() -> DataFrame:
    return DataFrame({"id": [1, 2], "event": ["click", "view"]})


def test_json_roundtrip(client, sample_df):
    assert sample_df.to_kafka("events", client=client) == 2
    result = read_kafka("events", client=client)
    tm.assert_frame_equal(result, sample_df, check_dtype=False)


def test_read_kafka_public_api(client, sample_df):
    to_kafka(sample_df, "events", client=client)
    result = pd.read_kafka("events", client=client)
    tm.assert_frame_equal(result, sample_df, check_dtype=False)


def test_nested_json_normalized(client):
    client.produce(
        "nested",
        json.dumps({"user": {"id": 1, "name": "ada"}, "score": 10}).encode(),
    )
    result = read_kafka("nested", client=client)
    expected = DataFrame({"user.id": [1], "user.name": ["ada"], "score": [10]})
    tm.assert_frame_equal(result, expected, check_like=True)


def test_normalize_false_keeps_nested_dict(client):
    client.produce("nested", json.dumps({"user": {"id": 1}}).encode())
    result = read_kafka("nested", client=client, normalize=False)
    assert result.loc[0, "user"] == {"id": 1}


def test_include_metadata_and_key(client, sample_df):
    sample_df.to_kafka("events", client=client, key="id")
    result = read_kafka("events", client=client, include_metadata=True)
    assert list(result.columns) == [
        "event",
        "kafka_topic",
        "kafka_partition",
        "kafka_offset",
        "kafka_timestamp",
        "kafka_key",
    ]
    tm.assert_series_equal(result["event"], sample_df["event"], check_names=True)
    assert result["kafka_topic"].tolist() == ["events", "events"]
    assert result["kafka_offset"].tolist() == [0, 1]
    assert result["kafka_key"].tolist() == ["1", "2"]


def test_max_records_and_group_offset(client, sample_df):
    sample_df.to_kafka("events", client=client)
    first = read_kafka("events", client=client, group_id="g", max_records=1)
    expected_first = sample_df.iloc[[0]].reset_index(drop=True)
    tm.assert_frame_equal(first, expected_first, check_dtype=False)
    second = read_kafka("events", client=client, group_id="g")
    expected_second = sample_df.iloc[[1]].reset_index(drop=True)
    tm.assert_frame_equal(second, expected_second, check_dtype=False)


def test_auto_offset_reset_latest_is_empty_snapshot(client, sample_df):
    sample_df.to_kafka("events", client=client)
    result = read_kafka("events", client=client, auto_offset_reset="latest")
    tm.assert_frame_equal(result, DataFrame())


def test_empty_topic(client):
    result = read_kafka("missing", client=client)
    tm.assert_frame_equal(result, DataFrame())


def test_table_format_roundtrip(client, sample_df):
    assert sample_df.to_kafka("events", client=client, value_format="table") == 1
    result = read_kafka("events", client=client, value_format="table")
    tm.assert_frame_equal(result, sample_df.reset_index(drop=True))


def test_pickle_format_preserves_dtypes(client):
    df = DataFrame(
        {
            "n": pd.array([1, 2], dtype="Int64"),
            "cat": pd.Categorical(["a", "b"]),
        }
    )
    df.to_kafka("events", client=client, value_format="pickle")
    result = read_kafka("events", client=client, value_format="pickle")
    tm.assert_frame_equal(result, df)


def test_raw_bytes_roundtrip(client):
    df = DataFrame({"payload": [b"abc", b"def"]})
    df.to_kafka("bin", client=client, value_format="raw")
    result = read_kafka("bin", client=client, value_format="raw")
    tm.assert_frame_equal(result, DataFrame({"value": [b"abc", b"def"]}))


def test_parse_dates_missing_column_is_noop(client):
    client.produce("d", json.dumps({"n": 1}).encode())
    result = read_kafka("d", client=client, parse_dates=["ts"])
    tm.assert_frame_equal(result, DataFrame({"n": [1]}), check_dtype=False)


def test_value_columns_and_include_index(client):
    df = DataFrame({"a": [1], "b": [2]}, index=pd.Index(["r"], name="row"))
    df.to_kafka("t", client=client, value_columns=["b"], include_index=True)
    result = read_kafka("t", client=client)
    expected = DataFrame({"row": ["r"], "b": [2]})
    tm.assert_frame_equal(result, expected, check_like=True, check_dtype=False)


def test_engine_memory_singleton():
    reset_memory_client()
    df = DataFrame({"x": [1]})
    assert df.to_kafka("mem", engine="memory") == 1
    result = read_kafka("mem", engine="memory")
    tm.assert_frame_equal(result, df, check_dtype=False)
    # same process-wide client
    assert get_memory_client() is get_memory_client()
    reset_memory_client()
    tm.assert_frame_equal(read_kafka("mem", engine="memory"), DataFrame())


def test_client_as_bootstrap_servers_arg(client, sample_df):
    sample_df.to_kafka("events", client)
    result = read_kafka("events", client)
    tm.assert_frame_equal(result, sample_df, check_dtype=False)


def test_missing_broker_raises(sample_df):
    with pytest.raises(ValueError, match="bootstrap_servers or client"):
        sample_df.to_kafka("events")
    with pytest.raises(ValueError, match="bootstrap_servers or client"):
        read_kafka("events")


def test_invalid_args(client, sample_df):
    with pytest.raises(ValueError, match="topic must be"):
        sample_df.to_kafka("", client=client)
    with pytest.raises(ValueError, match="value_format"):
        bad_format = "avro"
        sample_df.to_kafka("t", client=client, value_format=bad_format)
    with pytest.raises(KeyError, match="missing"):
        sample_df.to_kafka("t", client=client, key="missing")
    with pytest.raises(ValueError, match="engine"):
        read_kafka("t", engine="spark")
    with pytest.raises(ValueError, match="max_records"):
        read_kafka("t", client=client, max_records=-1)
    with pytest.raises(ValueError, match="auto_offset_reset"):
        read_kafka("t", client=client, auto_offset_reset="none")


def test_grpc_style_binary_deserializer(client):
    # length-prefixed fake protobuf / gRPC payload: user_id uint32 + name
    def encode(user_id: int, name: str) -> bytes:
        name_b = name.encode()
        return struct.pack(">I", user_id) + struct.pack(">H", len(name_b)) + name_b

    def decode(raw: bytes | None) -> dict:
        assert raw is not None
        user_id = struct.unpack(">I", raw[:4])[0]
        n = struct.unpack(">H", raw[4:6])[0]
        return {"user_id": user_id, "name": raw[6 : 6 + n].decode()}

    client.produce("grpc", encode(7, "ada"))
    client.produce("grpc", encode(8, "linus"))
    result = read_kafka("grpc", client=client, value_deserializer=decode)
    expected = DataFrame({"user_id": [7, 8], "name": ["ada", "linus"]})
    tm.assert_frame_equal(result, expected, check_dtype=False)


def test_value_serializer_rowwise(client, sample_df):
    def ser(row: dict) -> bytes:
        return json.dumps({"wrapped": row}).encode()

    sample_df.to_kafka("t", client=client, value_serializer=ser)
    result = read_kafka("t", client=client)
    expected = DataFrame(
        {"wrapped.id": [1, 2], "wrapped.event": ["click", "view"]}
    )
    tm.assert_frame_equal(result, expected, check_like=True, check_dtype=False)


def test_metadata_skipped_when_record_path_expands(client):
    payload = json.dumps({"id": 1, "items": [{"sku": "a"}, {"sku": "b"}]}).encode()
    client.produce("t", payload)
    with tm.assert_produces_warning(UserWarning, match="include_metadata"):
        result = read_kafka(
            "t",
            client=client,
            include_metadata=True,
            record_path="items",
        )
    tm.assert_frame_equal(result, DataFrame({"sku": ["a", "b"]}))


def test_kafka_python_import_error_names_pypi_package():
    import importlib.util

    if importlib.util.find_spec("kafka") is not None:
        pytest.skip("kafka-python is installed")
    client = KafkaPythonClient("localhost:9092")
    with pytest.raises(ImportError, match="kafka-python"):
        client.produce("t", b"x")


def test_raw_requires_single_column(client, sample_df):
    with pytest.raises(ValueError, match="single column"):
        sample_df.to_kafka("t", client=client, value_format="raw")


def test_normalize_generic_options_aliases():
    result = _normalize_kafka_options(
        {
            "security.protocol": "SASL_SSL",
            "sasl.mechanism": "PLAIN",
            "sasl.username": "user",
            "sasl.password": "secret",
            "ssl.ca.location": "/etc/ca.pem",
            "client.id": "pandas",
            "acks": "all",
            "linger.ms": 20,
            "compression.type": "gzip",
        }
    )
    assert result == {
        "security_protocol": "SASL_SSL",
        "sasl_mechanism": "PLAIN",
        "sasl_plain_username": "user",
        "sasl_plain_password": "secret",
        "ssl_cafile": "/etc/ca.pem",
        "client_id": "pandas",
        "acks": "all",
        "linger_ms": 20,
        "compression_type": "gzip",
    }


def test_generic_options_must_be_a_dict(client):
    with pytest.raises(TypeError, match="options must be a dict"):
        read_kafka("t", client=client, options=["security.protocol"])


def test_generic_options_bootstrap_and_security_on_kafka_python_client():
    resolved, pandas_layer = _resolve_client(
        None,
        None,
        "kafka-python",
        None,
        {"session_timeout_ms": 15000},
        options={
            "bootstrap.servers": "broker:9093",
            "security.protocol": "SASL_SSL",
            "sasl.username": "key",
            "sasl.password": "secret",
            "group.id": "pandas-batch",
            "auto.offset.reset": "latest",
            "client.id": "pandas",
        },
    )
    assert isinstance(resolved, KafkaPythonClient)
    assert resolved.bootstrap_servers == "broker:9093"
    assert resolved.producer_config["security_protocol"] == "SASL_SSL"
    assert resolved.producer_config["sasl_plain_username"] == "key"
    assert resolved.producer_config["client_id"] == "pandas"
    assert resolved.consumer_config["session_timeout_ms"] == 15000
    assert resolved.consumer_config["security_protocol"] == "SASL_SSL"
    assert pandas_layer == {
        "bootstrap_servers": "broker:9093",
        "group_id": "pandas-batch",
        "auto_offset_reset": "latest",
    }


def test_producer_config_overrides_generic_options():
    resolved, _ = _resolve_client(
        "localhost:9092",
        None,
        "kafka-python",
        {"client_id": "override"},
        None,
        options={"client.id": "from-options"},
    )
    assert resolved.producer_config["client_id"] == "override"


def test_group_id_and_offset_from_options(client, sample_df):
    sample_df.to_kafka("events", client=client)
    first = read_kafka(
        "events",
        client=client,
        options={"group.id": "g", "auto.offset.reset": "earliest"},
        max_records=1,
    )
    expected_first = sample_df.iloc[[0]].reset_index(drop=True)
    tm.assert_frame_equal(first, expected_first, check_dtype=False)
    second = read_kafka("events", client=client, options={"group.id": "g"})
    expected_second = sample_df.iloc[[1]].reset_index(drop=True)
    tm.assert_frame_equal(second, expected_second, check_dtype=False)


def test_explicit_group_id_overrides_options(client, sample_df):
    sample_df.to_kafka("events", client=client)
    result = read_kafka(
        "events",
        client=client,
        group_id="explicit",
        options={"group.id": "from-options"},
        max_records=1,
    )
    tm.assert_frame_equal(
        result, sample_df.iloc[[0]].reset_index(drop=True), check_dtype=False
    )
    remaining = read_kafka("events", client=client, group_id="explicit")
    tm.assert_frame_equal(
        remaining, sample_df.iloc[[1]].reset_index(drop=True), check_dtype=False
    )
