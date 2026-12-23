"""A small, bounded, dependency-free metrics registry with Prometheus text exposition.

Design rules that keep it safe to expose:

* **Closed label vocabularies.** Every label declares the exact set of values it may take.
  Anything else is recorded as ``other``. Identifiers (request ids, document ids, file names,
  URIs, questions) therefore *cannot* become label values, by construction.
* **Bounded series.** Each metric also has a hard cap on distinct series; extra series are
  counted in ``rag_metrics_dropped_series_total`` instead of being stored.
* **No content.** Metrics hold numbers only.
"""

import math
import re
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

OTHER = "other"
_NAME = re.compile(r"^rag_[a-z][a-z0-9_]*$")
_LABEL = re.compile(r"^[a-z][a-z0-9_]*$")
DEFAULT_BUCKETS = (0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0)
COUNT_BUCKETS = (0, 1, 2, 3, 5, 8, 13, 21, 34, 55, 100)


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _fmt(value: float) -> str:
    if math.isinf(value):
        return "+Inf" if value > 0 else "-Inf"
    return repr(float(value)) if not float(value).is_integer() else str(int(value))


@dataclass(slots=True)
class _Metric:
    name: str
    help: str
    kind: str
    label_names: tuple[str, ...]
    allowed: dict[str, frozenset[str]]
    registry: "MetricsRegistry"
    buckets: tuple[float, ...] = ()
    values: dict[tuple[str, ...], float] = field(default_factory=dict)
    hist: dict[tuple[str, ...], list[float]] = field(default_factory=dict)  # counts..., sum

    def _key(self, labels: Mapping[str, str]) -> tuple[str, ...] | None:
        unexpected = set(labels) - set(self.label_names)
        if unexpected or set(self.label_names) - set(labels):
            msg = f"{self.name}: labels must be exactly {self.label_names}"
            raise ValueError(msg)
        key = tuple(labels[n] if labels[n] in self.allowed[n] else OTHER for n in self.label_names)
        known = self.values if self.kind != "histogram" else self.hist
        if key not in known and len(known) >= self.registry.max_series:
            self.registry.dropped += 1
            return None
        return key


class Counter:
    """A monotonically increasing value."""

    def __init__(self, metric: _Metric) -> None:
        self._m = metric

    def inc(self, amount: float = 1.0, **labels: str) -> None:
        """Add ``amount`` (>= 0) to the series selected by ``labels``."""
        if amount < 0:
            msg = "counters cannot decrease"
            raise ValueError(msg)
        with self._m.registry.lock:
            key = self._m._key(labels)
            if key is not None:
                self._m.values[key] = self._m.values.get(key, 0.0) + amount


class Gauge:
    """A value that can go up and down."""

    def __init__(self, metric: _Metric) -> None:
        self._m = metric

    def set(self, value: float, **labels: str) -> None:
        """Set the series to ``value``."""
        with self._m.registry.lock:
            key = self._m._key(labels)
            if key is not None:
                self._m.values[key] = float(value)

    def inc(self, amount: float = 1.0, **labels: str) -> None:
        """Add ``amount`` (may be negative)."""
        with self._m.registry.lock:
            key = self._m._key(labels)
            if key is not None:
                self._m.values[key] = self._m.values.get(key, 0.0) + amount


class Histogram:
    """Cumulative-bucket histogram with fixed buckets."""

    def __init__(self, metric: _Metric) -> None:
        self._m = metric

    def observe(self, value: float, **labels: str) -> None:
        """Record one observation (negative and non-finite values are ignored)."""
        if not math.isfinite(value) or value < 0:
            return
        with self._m.registry.lock:
            key = self._m._key(labels)
            if key is None:
                return
            slots = self._m.hist.setdefault(key, [0.0] * (len(self._m.buckets) + 2))
            for index, bound in enumerate(self._m.buckets):
                if value <= bound:
                    slots[index] += 1
            slots[-2] += 1  # +Inf bucket == count
            slots[-1] += value  # sum


class MetricsRegistry:
    """Holds metrics, runs scrape-time collectors and renders Prometheus text."""

    def __init__(self, *, max_series: int = 200) -> None:
        if max_series < 1:
            msg = "max_series must be positive"
            raise ValueError(msg)
        self.max_series = max_series
        self.dropped = 0
        self.lock = threading.RLock()
        self._metrics: dict[str, _Metric] = {}
        self._collectors: list[Callable[[], None]] = []

    def _register(
        self,
        kind: str,
        name: str,
        help_text: str,
        labels: Mapping[str, Sequence[str]],
        buckets: tuple[float, ...] = (),
    ) -> _Metric:
        if not _NAME.match(name):
            msg = f"metric names must match {_NAME.pattern}: {name!r}"
            raise ValueError(msg)
        if name in self._metrics:
            msg = f"metric {name} is already registered"
            raise ValueError(msg)
        for label in labels:
            if not _LABEL.match(label) or label in {"le", "quantile"}:
                msg = f"invalid label name {label!r}"
                raise ValueError(msg)
        metric = _Metric(
            name=name,
            help=help_text,
            kind=kind,
            label_names=tuple(labels),
            allowed={k: frozenset(v) | {OTHER} for k, v in labels.items()},
            registry=self,
            buckets=tuple(buckets),
        )
        self._metrics[name] = metric
        return metric

    def counter(
        self, name: str, help_text: str, labels: Mapping[str, Sequence[str]] | None = None
    ) -> Counter:
        """Register a counter. ``labels`` maps each label name to its allowed values."""
        return Counter(self._register("counter", name, help_text, labels or {}))

    def gauge(
        self, name: str, help_text: str, labels: Mapping[str, Sequence[str]] | None = None
    ) -> Gauge:
        """Register a gauge."""
        return Gauge(self._register("gauge", name, help_text, labels or {}))

    def histogram(
        self,
        name: str,
        help_text: str,
        labels: Mapping[str, Sequence[str]] | None = None,
        buckets: Sequence[float] = DEFAULT_BUCKETS,
    ) -> Histogram:
        """Register a histogram with fixed ``buckets`` (sorted, finite)."""
        ordered = tuple(sorted(buckets))
        if not ordered or not all(math.isfinite(b) for b in ordered):
            msg = "histogram buckets must be non-empty and finite"
            raise ValueError(msg)
        return Histogram(self._register("histogram", name, help_text, labels or {}, ordered))

    def add_collector(self, collector: Callable[[], None]) -> None:
        """Register a callable run at every scrape (used to sample gauges)."""
        self._collectors.append(collector)

    def render(self) -> str:
        """Prometheus text exposition format 0.0.4."""
        for collector in self._collectors:
            collector()
        lines: list[str] = []
        with self.lock:
            for metric in sorted(self._metrics.values(), key=lambda m: m.name):
                lines.append(f"# HELP {metric.name} {metric.help}")
                lines.append(f"# TYPE {metric.name} {metric.kind}")
                if metric.kind == "histogram":
                    self._render_histogram(metric, lines)
                else:
                    for key, value in sorted(metric.values.items()):
                        lines.append(f"{metric.name}{self._labels(metric, key)} {_fmt(value)}")
            lines.append(
                "# HELP rag_metrics_dropped_series_total Series refused by the cardinality cap"
            )
            lines.append("# TYPE rag_metrics_dropped_series_total counter")
            lines.append(f"rag_metrics_dropped_series_total {self.dropped}")
        return "\n".join(lines) + "\n"

    @staticmethod
    def _labels(metric: _Metric, key: tuple[str, ...], extra: str = "") -> str:
        parts = [f'{n}="{_escape(v)}"' for n, v in zip(metric.label_names, key, strict=True)]
        if extra:
            parts.append(extra)
        return "{" + ",".join(parts) + "}" if parts else ""

    def _render_histogram(self, metric: _Metric, lines: list[str]) -> None:
        for key, slots in sorted(metric.hist.items()):
            for index, bound in enumerate(metric.buckets):
                label = self._labels(metric, key, f'le="{_fmt(bound)}"')
                lines.append(f"{metric.name}_bucket{label} {_fmt(slots[index])}")
            inf = self._labels(metric, key, 'le="+Inf"')
            lines.append(f"{metric.name}_bucket{inf} {_fmt(slots[-2])}")
            lines.append(f"{metric.name}_sum{self._labels(metric, key)} {_fmt(slots[-1])}")
            lines.append(f"{metric.name}_count{self._labels(metric, key)} {_fmt(slots[-2])}")

    def snapshot(self) -> dict[str, float]:
        """Flat ``name{labels} -> value`` view for tests and diagnostics."""
        out: dict[str, float] = {}
        with self.lock:
            for metric in self._metrics.values():
                if metric.kind == "histogram":
                    for key, slots in metric.hist.items():
                        out[f"{metric.name}_count{self._labels(metric, key)}"] = slots[-2]
                        out[f"{metric.name}_sum{self._labels(metric, key)}"] = slots[-1]
                else:
                    for key, value in metric.values.items():
                        out[f"{metric.name}{self._labels(metric, key)}"] = value
        return out
