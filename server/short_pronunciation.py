"""Align independent phone runs to stable, time-bounded short-sentence anchors."""

from dataclasses import dataclass

from .asr import TOKEN


@dataclass(frozen=True)
class _Arc:
    previous: int
    word: int
    variant: int
    position: int
    phone: str


def _lexicon_graph(covered):
    """Connect each word's alternate pronunciations between shared endpoints."""
    graph = [[]]
    for word, (_, variants) in enumerate(covered):
        start = len(graph) - 1
        terminal = []
        for variant, phones in enumerate(variants):
            node = start
            for position, phone in enumerate(phones):
                edge = _Arc(node, word, variant, position, phone)
                if position == len(phones) - 1:
                    terminal.append(edge)
                else:
                    node = len(graph)
                    graph.append([edge])
        graph.append(terminal)
    return graph


def _anchor_distances(covered, observations, text, start, end, padding, stride):
    distances = []
    for index, (window, _) in enumerate(covered):
        previous = covered[index - 1][0] if index else None
        following = covered[index + 1][0] if index + 1 < len(covered) else None
        lower, upper = window.first, window.last
        # An unmatched reference word blocks boundary extension. A run can reach
        # only into the immediately adjacent anchor or outside the sentence edges.
        if not TOKEN.search(text, previous.end_offset if previous else start, window.start_offset):
            lower = max(lower - padding, previous.first if previous else 0)
        if not TOKEN.search(text, window.end_offset, following.start_offset if following else end):
            upper = min(upper + padding, following.last) if following else upper + padding
        steps = []
        for run in observations:
            center = run.first + run.last
            if not 2 * lower <= center <= 2 * upper:
                steps.append(None)
                continue
            outside = max(2 * window.first - center, center - 2 * window.last, 0)
            steps.append((outside + 2 * stride - 1) // (2 * stride))
        distances.append(steps)
    return distances


def _score(previous, edit, substitution=0, distance=0):
    edits, substitutions, distance_frames = previous
    return edits + edit, substitutions + substitution, distance_frames + distance


def _transitions(graph, costs, distances, observations, node, count):
    if count:
        yield _score(costs[node][count - 1], 1), (node, count - 1), None
    for arc in graph[node]:
        yield _score(costs[arc.previous][count], 1), (arc.previous, count), arc
        if count:
            distance = distances[arc.word][count - 1]
            changed = arc.phone != observations[count - 1].phone
            # Outside a stable anchor, only an independently decoded matching label
            # can support a pairing. No forced-model labels enter the observations.
            if distance is not None and (not changed or distance == 0):
                yield (_score(costs[arc.previous][count - 1], changed, changed, distance),
                       (arc.previous, count - 1), arc)


def align_phone_runs(covered, observations, text, *, padding, stride, start_offset=0, end_offset=None):
    """Return best variants and unambiguous one-to-one matches for each word.

    Minimize edit distance, then prefer exact acoustic matches over substitutions
    and prefer matches nearer the ASR anchor. Inspect all paths tied on those criteria.
    """
    if not covered:
        return [], 0
    graph = _lexicon_graph(covered)
    end = len(text) if end_offset is None else end_offset
    distances = _anchor_distances(covered, observations, text, start_offset, end, padding, stride)
    active = [index for index, column in enumerate(zip(*distances, strict=True)) if any(
        distance is not None for distance in column)]
    observations = [observations[index] for index in active]
    distances = [[row[index] for index in active] for row in distances]
    costs = [[(0, 0, 0)]]
    costs.extend([] for _ in graph[1:])
    for node in range(len(graph)):
        for count in range(0 if node else 1, len(observations) + 1):
            costs[node].append(min(
                move[0] for move in _transitions(graph, costs, distances, observations, node, count)
            ))

    variants = [set() for _ in covered]
    placements = [set() for _ in observations]
    pending = [(len(graph) - 1, len(observations))]
    seen = set(pending)
    while pending:
        node, count = pending.pop()
        for cost, previous, arc in _transitions(graph, costs, distances, observations, node, count):
            if cost != costs[node][count]:
                continue
            if arc is not None:
                variants[arc.word].add(arc.variant)
            if count > previous[1]:
                placements[count - 1].add(None if arc is None else (arc.word, arc.position, arc.phone))
            if previous not in seen:
                seen.add(previous)
                pending.append(previous)

    paired = [[] for _ in covered]
    for observation, positions in zip(observations, placements, strict=True):
        if len(positions) == 1 and None not in positions:
            (word, _, phone), = positions
            paired[word].append((phone, observation))
    return [
        (tuple(options[index] for index in sorted(best)), matches)
        for (_, options), best, matches in zip(covered, variants, paired, strict=True)
    ], len(observations) - sum(map(len, paired))
