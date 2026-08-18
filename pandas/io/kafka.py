"""Kafka I/O: bounded reads and writes between DataFrames and Kafka topics.

This is the preferred pandas interface to Kafka. Collect records first, then
build a DataFrame once (optionally via :func:`json_normalize`) instead of
appending rows inside a consumer loop. Binary protobuf / gRPC payloads can be
decoded with ``value_deserializer``.
"""

from __future__ import annotations

import json
import pickle
import threading
import time
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    NamedTuple,
)
import warnings

from pandas.compat._optional import import_optional_dependency
from pandas.util._exceptions import find_stack_level

from pandas.core.api import DataFrame

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Hashable,
        Sequence,
    )

ValueFormat = Literal["json", "table", "pickle", "raw"]

__all__ = [
    "InMemoryKafkaClient",
    "KafkaPythonClient",
    "KafkaRecord",
    "get_memory_client",
    "read_kafka",
    "reset_memory_client",
    "to_kafka",
]


class KafkaRecord(NamedTuple):
    """A single Kafka message, independent of the underlying client."""

    topic: str
    partition: int
    offset: int
    timestamp: int
    key: bytes | None
    value: bytes | None


class InMemoryKafkaClient:
    """Thread-safe in-memory Kafka stand-in for tests, examples, and local use.

    Messages are stored per topic in produce order. When ``group_id`` is
    omitted, :meth:`consume` returns a snapshot from the beginning (or the
    end if ``auto_offset_reset='latest'``). When ``group_id`` is set, offsets
    are committed so later calls only return new messages.

    Examples
    --------
    >>> from pandas.io.kafka import InMemoryKafkaClient
    >>> client = InMemoryKafkaClient()
    >>> df = pd.DataFrame({"id": [1, 2], "event": ["a", "b"]})
    >>> df.to_kafka("events", client=client)
    2
    >>> pd.read_kafka("events", client=client)
       id event
    0   1     a
    1   2     b
    """

    def __init__(self) -> None:
        self._topics: dict[str, list[KafkaRecord]] = {}
        self._lock = threading.Lock()
        self._offsets: dict[tuple[str, str], int] = {}

    def reset(self) -> None:
        """Drop all topics and consumer offsets."""
        with self._lock:
            self._topics.clear()
            self._offsets.clear()

    def produce(
        self,
        topic: str,
        value: bytes | None,
        key: bytes | None = None,
        partition: int = 0,
        timestamp: int | None = None,
    ) -> int:
        """Append one message and return its offset."""
        if timestamp is None:
            timestamp = int(time.time() * 1000)
        with self._lock:
            records = self._topics.setdefault(topic, [])
            offset = len(records)
            records.append(
                KafkaRecord(
                    topic=topic,
                    partition=partition,
                    offset=offset,
                    timestamp=timestamp,
                    key=key,
                    value=value,
                )
            )
            return offset

    def flush(self) -> None:
        """No-op; in-memory produces are immediately visible."""
        return None

    def consume(
        self,
        topic: str,
        *,
        max_records: int | None = None,
        timeout: float = 5.0,
        auto_offset_reset: str = "earliest",
        group_id: str | None = None,
    ) -> list[KafkaRecord]:
        """Return a bounded batch of messages for ``topic``.

        ``timeout`` is accepted for API compatibility with live brokers; all
        currently stored messages are available immediately.
        """
        _ = timeout
        with self._lock:
            records = list(self._topics.get(topic, []))
            if group_id is None:
                start = 0 if auto_offset_reset != "latest" else len(records)
            else:
                start = self._offsets.get(
                    (group_id, topic),
                    0 if auto_offset_reset != "latest" else len(records),
                )
            batch = records[start:]
            if max_records is not None:
                batch = batch[:max_records]
            if group_id is not None:
                self._offsets[(group_id, topic)] = start + len(batch)
            return batch


class KafkaPythonClient:
    """Kafka client backed by the optional ``kafka-python`` package."""

    def __init__(
        self,
        bootstrap_servers: str | list[str],
        *,
        producer_config: dict[str, Any] | None = None,
        consumer_config: dict[str, Any] | None = None,
    ) -> None:
        self.bootstrap_servers = bootstrap_servers
        self.producer_config = dict(producer_config or {})
        self.consumer_config = dict(consumer_config or {})
        self._producer: Any | None = None

    def _kafka_mod(self) -> Any:
        extra = "Install kafka-python to talk to a Kafka cluster."
        return import_optional_dependency("kafka", extra=extra)

    def _get_producer(self) -> Any:
        if self._producer is None:
            kafka = self._kafka_mod()
            self._producer = kafka.KafkaProducer(
                bootstrap_servers=self.bootstrap_servers,
                **self.producer_config,
            )
        return self._producer

    def produce(
        self,
        topic: str,
        value: bytes | None,
        key: bytes | None = None,
        partition: int | None = None,
        timestamp: int | None = None,
    ) -> None:
        kwargs: dict[str, Any] = {"value": value, "key": key}
        if partition is not None:
            kwargs["partition"] = partition
        if timestamp is not None:
            kwargs["timestamp_ms"] = timestamp
        self._get_producer().send(topic, **kwargs)

    def flush(self) -> None:
        producer = self._producer
        if producer is not None:
            producer.flush()

    def consume(
        self,
        topic: str,
        *,
        max_records: int | None = None,
        timeout: float = 5.0,
        auto_offset_reset: str = "earliest",
        group_id: str | None = None,
    ) -> list[KafkaRecord]:
        kafka = self._kafka_mod()
        timeout_ms = max(int(timeout * 1000), 0)
        consumer = kafka.KafkaConsumer(
            topic,
            bootstrap_servers=self.bootstrap_servers,
            group_id=group_id,
            auto_offset_reset=auto_offset_reset,
            enable_auto_commit=group_id is not None,
            consumer_timeout_ms=timeout_ms,
            **self.consumer_config,
        )
        records: list[KafkaRecord] = []
        try:
            for msg in consumer:
                records.append(
                    KafkaRecord(
                        topic=msg.topic,
                        partition=msg.partition,
                        offset=msg.offset,
                        timestamp=msg.timestamp,
                        key=msg.key,
                        value=msg.value,
                    )
                )
                if max_records is not None and len(records) >= max_records:
                    break
        finally:
            consumer.close()
        return records


_DEFAULT_MEMORY_CLIENT: InMemoryKafkaClient | None = None
_DEFAULT_MEMORY_LOCK = threading.Lock()


def get_memory_client() -> InMemoryKafkaClient:
    """Return the process-wide in-memory Kafka client, creating it if needed."""
    global _DEFAULT_MEMORY_CLIENT
    with _DEFAULT_MEMORY_LOCK:
        if _DEFAULT_MEMORY_CLIENT is None:
            _DEFAULT_MEMORY_CLIENT = InMemoryKafkaClient()
        return _DEFAULT_MEMORY_CLIENT


def reset_memory_client() -> None:
    """Replace the process-wide in-memory client with a fresh instance."""
    global _DEFAULT_MEMORY_CLIENT
    with _DEFAULT_MEMORY_LOCK:
        _DEFAULT_MEMORY_CLIENT = InMemoryKafkaClient()


def _is_client(obj: Any) -> bool:
    return hasattr(obj, "produce") and hasattr(obj, "consume") and hasattr(obj, "flush")


# Kafka / librdkafka dotted names (and a few aliases) -> kafka-python kwargs.
_OPTION_ALIASES: dict[str, str] = {
    "sasl.username": "sasl_plain_username",
    "sasl.password": "sasl_plain_password",
    "sasl_username": "sasl_plain_username",
    "sasl_password": "sasl_plain_password",
    "ssl.ca.location": "ssl_cafile",
    "ssl.cafile": "ssl_cafile",
    "ssl.certificate.location": "ssl_certfile",
    "ssl.key.location": "ssl_keyfile",
    "ssl.key.password": "ssl_password",
    "ssl.ca.pem": "ssl_cafile",
}

# Pandas-level keys pulled out of ``options`` instead of forwarded to the client.
_PANDAS_OPTION_KEYS = frozenset(
    {"bootstrap_servers", "group_id", "auto_offset_reset"}
)


def _normalize_kafka_options(options: dict[str, Any] | None) -> dict[str, Any]:
    """Normalize generic Kafka option names to kafka-python keyword arguments.

    Accepts librdkafka / Java dotted keys (``security.protocol``),
    kafka-python names (``security_protocol``), and a few aliases
    (``sasl.username`` -> ``sasl_plain_username``). Unknown keys have
    dots replaced with underscores and are passed through.
    """
    if options is None:
        return {}
    if not isinstance(options, dict):
        raise TypeError(f"options must be a dict, got {type(options).__name__}")

    normalized: dict[str, Any] = {}
    for raw_key, value in options.items():
        if not isinstance(raw_key, str):
            raise TypeError(
                f"options keys must be strings, got {type(raw_key).__name__}"
            )
        if raw_key in _OPTION_ALIASES:
            key = _OPTION_ALIASES[raw_key]
        elif "." in raw_key:
            key = raw_key.replace(".", "_")
        else:
            key = raw_key
        normalized[key] = value
    return normalized


def _split_generic_options(
    options: dict[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return ``(pandas_layer, kafka_client)`` option dicts."""
    normalized = _normalize_kafka_options(options)
    pandas_layer = {
        key: value
        for key, value in normalized.items()
        if key in _PANDAS_OPTION_KEYS
    }
    kafka_client = {
        key: value
        for key, value in normalized.items()
        if key not in _PANDAS_OPTION_KEYS
    }
    return pandas_layer, kafka_client


def _merge_client_config(
    generic: dict[str, Any], extra: dict[str, Any] | None
) -> dict[str, Any]:
    """Merge generic ``options`` with engine-specific config (extra wins)."""
    merged = dict(generic)
    if extra:
        merged.update(extra)
    return merged


def _resolve_client(
    bootstrap_servers: str | list[str] | Any | None,
    client: Any | None,
    engine: str,
    producer_config: dict[str, Any] | None,
    consumer_config: dict[str, Any] | None,
    options: dict[str, Any] | None = None,
) -> tuple[Any, dict[str, Any]]:
    pandas_layer, kafka_opts = _split_generic_options(options)
    producer_config = _merge_client_config(kafka_opts, producer_config)
    consumer_config = _merge_client_config(kafka_opts, consumer_config)

    if bootstrap_servers is None:
        bootstrap_servers = pandas_layer.get("bootstrap_servers")

    if client is not None:
        if not _is_client(client):
            raise TypeError(
                "client must implement produce, consume, and flush "
                f"(got {type(client).__name__})"
            )
        return client, pandas_layer
    if _is_client(bootstrap_servers):
        return bootstrap_servers, pandas_layer

    engine = engine.lower()
    if engine not in {"auto", "memory", "kafka-python"}:
        raise ValueError(
            "engine must be one of 'auto', 'memory', 'kafka-python', "
            f"got {engine!r}"
        )

    if engine == "memory":
        return get_memory_client(), pandas_layer

    if bootstrap_servers is None:
        if engine == "auto":
            raise ValueError(
                "Must provide bootstrap_servers or client; "
                "use engine='memory' for the in-process broker."
            )
        raise ValueError("bootstrap_servers is required with engine='kafka-python'")

    return (
        KafkaPythonClient(
            bootstrap_servers,
            producer_config=producer_config,
            consumer_config=consumer_config,
        ),
        pandas_layer,
    )


def _encode_key(key: Any) -> bytes | None:
    if key is None:
        return None
    if isinstance(key, bytes):
        return key
    if isinstance(key, bytearray):
        return bytes(key)
    return str(key).encode("utf-8")


def _encode_value(
    obj: Any,
    value_format: str,
    serializer: Callable[[Any], bytes | str] | None,
) -> bytes:
    if serializer is not None:
        encoded = serializer(obj)
        if isinstance(encoded, str):
            return encoded.encode("utf-8")
        if not isinstance(encoded, (bytes, bytearray)):
            raise TypeError("value_serializer must return bytes or str")
        return bytes(encoded)

    if value_format == "json":
        return json.dumps(obj, default=str, ensure_ascii=False).encode("utf-8")
    if value_format == "table":
        if not isinstance(obj, DataFrame):
            raise TypeError("value_format='table' expects a DataFrame")
        return obj.to_json(orient="table", date_format="iso").encode("utf-8")
    if value_format == "pickle":
        return pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    if value_format == "raw":
        if obj is None:
            return b""
        if isinstance(obj, bytes):
            return obj
        if isinstance(obj, bytearray):
            return bytes(obj)
        if isinstance(obj, str):
            return obj.encode("utf-8")
        raise TypeError("value_format='raw' requires bytes or str values")
    raise ValueError(
        "value_format must be one of 'json', 'table', 'pickle', 'raw', "
        f"got {value_format!r}"
    )


def _decode_json(raw: bytes | None) -> Any:
    if raw is None or raw == b"":
        return {}
    return json.loads(raw.decode("utf-8"))


def _json_records_from_frame(
    df: DataFrame,
    *,
    value_columns: list[Hashable] | None,
    include_index: bool,
) -> list[dict[str, Any]]:
    out = df if value_columns is None else df.loc[:, list(value_columns)]
    if include_index:
        out = out.reset_index()
    # to_json handles numpy / datetime dtypes that json.dumps does not.
    return json.loads(out.to_json(orient="records", date_format="iso"))


def _records_to_frame(
    payloads: list[Any],
    *,
    normalize: bool,
    parse_dates: Sequence[Hashable] | None,
    record_path: str | list | None,
    max_level: int | None,
) -> DataFrame:
    from pandas import to_datetime

    from pandas.io.json._normalize import json_normalize

    if not payloads:
        return DataFrame()

    if all(isinstance(payload, dict) for payload in payloads):
        if normalize:
            frame = json_normalize(
                payloads, record_path=record_path, max_level=max_level
            )
        else:
            frame = DataFrame(payloads)
    else:
        frame = DataFrame({"value": payloads})

    if parse_dates:
        for col in parse_dates:
            if col in frame.columns:
                frame[col] = to_datetime(frame[col], errors="coerce")
    return frame


def _attach_metadata(
    frame: DataFrame, records: list[KafkaRecord], *, decode_key: bool
) -> DataFrame:
    n = len(frame)
    if n == 0:
        return DataFrame(
            {
                **{col: [] for col in frame.columns},
                "kafka_topic": [],
                "kafka_partition": [],
                "kafka_offset": [],
                "kafka_timestamp": [],
                "kafka_key": [],
            }
        )

    if n != len(records):
        # json_normalize with record_path can expand one message into many rows.
        # Repeat metadata for each source record's exploded rows is ambiguous,
        # so skip attaching in that case.
        warnings.warn(
            "include_metadata=True is ignored when json_normalize expands "
            "records into a different number of rows.",
            UserWarning,
            stacklevel=find_stack_level(),
        )
        return frame

    frame = frame.copy()
    frame["kafka_topic"] = [rec.topic for rec in records]
    frame["kafka_partition"] = [rec.partition for rec in records]
    frame["kafka_offset"] = [rec.offset for rec in records]
    frame["kafka_timestamp"] = [rec.timestamp for rec in records]
    keys: list[str | bytes | None] = []
    for rec in records:
        if rec.key is None:
            keys.append(None)
        elif decode_key:
            try:
                keys.append(rec.key.decode("utf-8"))
            except UnicodeDecodeError:
                keys.append(rec.key)
        else:
            keys.append(rec.key)
    frame["kafka_key"] = keys
    return frame


def _maybe_attach_metadata(
    frame: DataFrame, records: list[KafkaRecord], include_metadata: bool
) -> DataFrame:
    if not include_metadata:
        return frame
    return _attach_metadata(frame, records, decode_key=True)


def to_kafka(
    df: DataFrame,
    topic: str,
    bootstrap_servers: str | list[str] | Any | None = None,
    *,
    client: Any | None = None,
    key: Hashable | None = None,
    value_columns: list[Hashable] | None = None,
    value_format: ValueFormat = "json",
    include_index: bool = False,
    value_serializer: Callable[[Any], bytes | str] | None = None,
    options: dict[str, Any] | None = None,
    producer_config: dict[str, Any] | None = None,
    engine: str = "auto",
) -> int:
    """
    Write a DataFrame to a Kafka topic.

    By default each row becomes one JSON message. Use ``value_format='table'``
    or ``'pickle'`` to publish the frame as a single typed batch, and
    ``value_serializer`` for protobuf / gRPC payloads.

    Parameters
    ----------
    df : DataFrame
        Data to publish.
    topic : str
        Kafka topic name.
    bootstrap_servers : str, list of str, or client, optional
        Broker address(es), or an object implementing ``produce`` / ``consume``
        / ``flush`` (for example :class:`InMemoryKafkaClient`). Ignored when
        ``client`` is passed.
    client : Kafka client, optional
        Existing client. Takes precedence over ``bootstrap_servers``.
    key : Hashable, optional
        Column whose values are used as Kafka message keys.
    value_columns : list of Hashable, optional
        Subset of columns written as the message value. Default is all columns
        except ``key`` when ``key`` is set.
    value_format : {'json', 'table', 'pickle', 'raw'}, default 'json'
        * ``json``: one JSON object per row (streaming-friendly).
        * ``table``: one pandas table-schema JSON message for the whole frame.
        * ``pickle``: one pickled DataFrame message.
        * ``raw``: one message per row from a single bytes/str column.
    include_index : bool, default False
        Include the DataFrame index in JSON row payloads.
    value_serializer : callable, optional
        ``callable(obj) -> bytes | str`` used instead of ``value_format``.
        For row-wise JSON, ``obj`` is a dict; for ``table`` / ``pickle`` it is
        the DataFrame. Use this for protobuf / gRPC message encoding.
    options : dict, optional
        Generic Kafka client options. Keys may use Kafka / librdkafka dotted
        names or kafka-python names. See the user guide for the full table.
        Typical keys:

        * ``security.protocol`` / ``security_protocol``
        * ``sasl.mechanism``, ``sasl.username``, ``sasl.password``
        * ``ssl.ca.location`` / ``ssl_cafile``
        * ``client.id`` / ``client_id``
        * ``acks``, ``retries``, ``linger.ms``, ``compression.type``
        * ``bootstrap.servers`` (used if ``bootstrap_servers`` is omitted)

        ``producer_config`` overrides overlapping keys.
    producer_config : dict, optional
        Extra keyword arguments for ``kafka.KafkaProducer``.
    engine : {'auto', 'memory', 'kafka-python'}, default 'auto'
        ``memory`` uses an in-process broker (no Kafka install). ``auto``
        uses ``client`` / ``bootstrap_servers``, or ``kafka-python`` when
        brokers are given.

    Returns
    -------
    int
        Number of Kafka messages produced.

    See Also
    --------
    read_kafka : Read a bounded batch of Kafka messages into a DataFrame.

    Examples
    --------
    >>> from pandas.io.kafka import InMemoryKafkaClient
    >>> client = InMemoryKafkaClient()
    >>> df = pd.DataFrame({"id": [1, 2], "event": ["click", "view"]})
    >>> df.to_kafka("events", client=client)
    2
    >>> pd.read_kafka("events", client=client)
       id  event
    0   1  click
    1   2   view
    """
    if not isinstance(df, DataFrame):
        raise TypeError(f"to_kafka requires a DataFrame, got {type(df).__name__}")
    if not isinstance(topic, str) or not topic:
        raise ValueError("topic must be a non-empty string")
    if value_format not in {"json", "table", "pickle", "raw"}:
        raise ValueError(
            "value_format must be one of 'json', 'table', 'pickle', 'raw', "
            f"got {value_format!r}"
        )

    resolved, _pandas_opts = _resolve_client(
        bootstrap_servers, client, engine, producer_config, None, options=options
    )

    data = df
    key_values: list[Any] | None = None
    if key is not None:
        if key not in df.columns:
            raise KeyError(f"key column {key!r} is not in DataFrame")
        key_values = list(df[key])
        if value_columns is None and value_format == "json":
            data = df.drop(columns=[key])

    if value_format in {"table", "pickle"}:
        payload = data if value_columns is None else data.loc[:, list(value_columns)]
        if not include_index and value_format == "table":
            payload = payload.reset_index(drop=True)
        encoded = _encode_value(payload, value_format, value_serializer)
        msg_key = _encode_key(key_values[0]) if key_values else None
        resolved.produce(topic, encoded, key=msg_key)
        resolved.flush()
        return 1

    if value_format == "raw":
        if value_columns is None:
            if data.shape[1] != 1:
                raise ValueError(
                    "value_format='raw' requires a single column or value_columns"
                )
            col = data.columns[0]
        elif len(value_columns) != 1:
            raise ValueError("value_format='raw' accepts exactly one value column")
        else:
            col = value_columns[0]
        count = 0
        for i, value in enumerate(data[col]):
            msg_key = _encode_key(key_values[i]) if key_values is not None else None
            resolved.produce(
                topic, _encode_value(value, "raw", value_serializer), key=msg_key
            )
            count += 1
        resolved.flush()
        return count

    records = _json_records_from_frame(
        data, value_columns=value_columns, include_index=include_index
    )
    count = 0
    for i, record in enumerate(records):
        msg_key = _encode_key(key_values[i]) if key_values is not None else None
        resolved.produce(
            topic, _encode_value(record, "json", value_serializer), key=msg_key
        )
        count += 1
    resolved.flush()
    return count


def read_kafka(
    topic: str,
    bootstrap_servers: str | list[str] | Any | None = None,
    *,
    client: Any | None = None,
    group_id: str | None = None,
    max_records: int | None = None,
    timeout: float = 5.0,
    auto_offset_reset: str | None = None,
    value_format: ValueFormat = "json",
    include_metadata: bool = False,
    normalize: bool = True,
    parse_dates: Sequence[Hashable] | None = None,
    record_path: str | list | None = None,
    max_level: int | None = None,
    value_deserializer: Callable[[bytes | None], Any] | None = None,
    options: dict[str, Any] | None = None,
    consumer_config: dict[str, Any] | None = None,
    engine: str = "auto",
) -> DataFrame:
    """
    Read a bounded batch of Kafka messages into a DataFrame.

    Kafka is unbounded; pandas is not. This reader always stops at
    ``max_records`` or ``timeout``, then builds **one** DataFrame from the
    collected payloads. Nested JSON is flattened with :func:`json_normalize`
    (the usual alternative — appending a DataFrame per message — is slow and
    fragmented). Pass ``value_deserializer`` to decode protobuf / gRPC bodies.

    Parameters
    ----------
    topic : str
        Kafka topic to read.
    bootstrap_servers : str, list of str, or client, optional
        Broker address(es), or an in-memory / custom client. Ignored when
        ``client`` is passed.
    client : Kafka client, optional
        Existing client implementing ``produce``, ``consume``, and ``flush``.
    group_id : str, optional
        Consumer group. When set, offsets are committed so later calls
        continue from the last message. When omitted, the read is a snapshot
        from ``auto_offset_reset``.
    max_records : int, optional
        Maximum messages to read. ``None`` reads until ``timeout`` (or all
        currently available messages for the in-memory engine).
    timeout : float, default 5.0
        Seconds to wait for additional messages on a live cluster.
    auto_offset_reset : {'earliest', 'latest'}, default 'earliest'
        Where to start when there is no committed offset. May also be set
        via ``options['auto.offset.reset']``.
    value_format : {'json', 'table', 'pickle', 'raw'}, default 'json'
        How to decode message values. Ignored when ``value_deserializer`` is
        given, except that ``table`` / ``pickle`` still concatenate frames.
    include_metadata : bool, default False
        Add ``kafka_topic``, ``kafka_partition``, ``kafka_offset``,
        ``kafka_timestamp``, and ``kafka_key`` columns.
    normalize : bool, default True
        Flatten nested JSON objects with :func:`json_normalize`.
    parse_dates : list of Hashable, optional
        Columns to convert with :func:`to_datetime`.
    record_path : str or list of str, optional
        Forwarded to :func:`json_normalize` for list-valued nested fields.
    max_level : int, optional
        Forwarded to :func:`json_normalize`.
    value_deserializer : callable, optional
        ``callable(bytes | None) -> Any`` applied to each message value.
        Return a dict (or list of dicts via ``record_path``) for tabular
        output. Use this for protobuf ``ParseFromString`` / gRPC payloads.
    options : dict, optional
        Generic Kafka client options. Same keys as :func:`to_kafka`. Also
        accepts ``group.id`` / ``group_id`` and ``auto.offset.reset`` when
        the corresponding arguments are omitted. ``consumer_config``
        overrides overlapping keys.
    consumer_config : dict, optional
        Extra keyword arguments for ``kafka.KafkaConsumer``.
    engine : {'auto', 'memory', 'kafka-python'}, default 'auto'
        See :func:`to_kafka`.

    Returns
    -------
    DataFrame
        One row per Kafka message (or per expanded nested record).

    See Also
    --------
    DataFrame.to_kafka : Publish a DataFrame to Kafka.
    json_normalize : Flatten nested JSON objects.

    Examples
    --------
    >>> from pandas.io.kafka import InMemoryKafkaClient
    >>> client = InMemoryKafkaClient()
    >>> pd.DataFrame({"user": ["a"], "score": [10]}).to_kafka(
    ...     "metrics", client=client
    ... )
    1
    >>> pd.read_kafka("metrics", client=client)
      user  score
    0    a     10

    Decode a custom binary (e.g. protobuf / gRPC) payload:

    >>> def decode(raw):
    ...     return {"n": int.from_bytes(raw, "big")}
    >>> client.produce("proto", (7).to_bytes(2, "big"))
    0
    >>> pd.read_kafka("proto", client=client, value_deserializer=decode)
       n
    0  7
    """
    if not isinstance(topic, str) or not topic:
        raise ValueError("topic must be a non-empty string")
    if max_records is not None and max_records < 0:
        raise ValueError("max_records must be non-negative")
    if timeout < 0:
        raise ValueError("timeout must be non-negative")
    if auto_offset_reset not in {None, "earliest", "latest"}:
        raise ValueError(
            "auto_offset_reset must be 'earliest' or 'latest', "
            f"got {auto_offset_reset!r}"
        )
    if value_format not in {"json", "table", "pickle", "raw"}:
        raise ValueError(
            "value_format must be one of 'json', 'table', 'pickle', 'raw', "
            f"got {value_format!r}"
        )

    resolved, pandas_opts = _resolve_client(
        bootstrap_servers,
        client,
        engine,
        None,
        consumer_config,
        options=options,
    )
    if group_id is None:
        group_id = pandas_opts.get("group_id")
    if auto_offset_reset is None:
        auto_offset_reset = pandas_opts.get("auto_offset_reset", "earliest")
    if auto_offset_reset not in {"earliest", "latest"}:
        raise ValueError(
            "auto_offset_reset must be 'earliest' or 'latest', "
            f"got {auto_offset_reset!r}"
        )
    records = resolved.consume(
        topic,
        max_records=max_records,
        timeout=timeout,
        auto_offset_reset=auto_offset_reset,
        group_id=group_id,
    )

    if value_deserializer is not None:
        payloads = [value_deserializer(rec.value) for rec in records]
        if payloads and all(isinstance(payload, DataFrame) for payload in payloads):
            from pandas import concat

            frame = concat(payloads, ignore_index=True)
        else:
            frame = _records_to_frame(
                payloads,
                normalize=normalize,
                parse_dates=parse_dates,
                record_path=record_path,
                max_level=max_level,
            )
        return _maybe_attach_metadata(frame, records, include_metadata)

    if value_format == "pickle":
        from pandas import concat

        frames = [
            pickle.loads(rec.value) if rec.value else DataFrame() for rec in records
        ]
        frame = concat(frames) if frames else DataFrame()
        return _maybe_attach_metadata(frame, records, include_metadata)

    if value_format == "table":
        from io import StringIO

        from pandas import concat

        from pandas.io.json import read_json

        frames = []
        for rec in records:
            if not rec.value:
                continue
            frames.append(
                read_json(StringIO(rec.value.decode("utf-8")), orient="table")
            )
        frame = concat(frames, ignore_index=True) if frames else DataFrame()
        return _maybe_attach_metadata(frame, records, include_metadata)

    if value_format == "raw":
        values = [rec.value for rec in records]
        frame = DataFrame({"value": values})
        return _maybe_attach_metadata(frame, records, include_metadata)

    payloads = [_decode_json(rec.value) for rec in records]
    frame = _records_to_frame(
        payloads,
        normalize=normalize,
        parse_dates=parse_dates,
        record_path=record_path,
        max_level=max_level,
    )
    return _maybe_attach_metadata(frame, records, include_metadata)
