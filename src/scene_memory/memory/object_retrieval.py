from __future__ import annotations

from scene_memory.memory.object_association import feature_cosine
from scene_memory.memory.object_memory import State


def rank_objects(records, text_feature, *, top_k=3, allowed_states:str | State=None) -> list[tuple]:
    """
    Rank present records by default, or filter by enum members or state names.
    Params:
        allowed_states: "not_observed", "missing", ("not_observed", "missing"). can also directly pass State Class

    Returns:
        list of top_k tuple, each tuple contains (object_id, similarity, last_points_world, state, last_seen)
    """
    if allowed_states is None:
        states = {State.PRESENT}
    else:
        if isinstance(allowed_states, (State, str)):
            allowed_states = (allowed_states,)
        try:
            states = {
                State[state.strip().upper()] if isinstance(state, str) else state
                for state in allowed_states
            }
        except KeyError as exc:
            raise ValueError(f"Unknown object state: {exc.args[0]!r}") from exc

    candidates = []
    for record in records:
        if record.state not in states:
            continue
        similarity = feature_cosine(record.feature, text_feature)
        if similarity is not None:
            candidates.append((record.object_id, similarity, record.last_points_world, record.state, record.last_seen))

    candidates.sort(key=lambda candidate: candidate[1], reverse=True)
    return candidates[:top_k]
