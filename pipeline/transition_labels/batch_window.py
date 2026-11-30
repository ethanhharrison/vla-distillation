"""Reserve execution headroom, not just upload headroom, for asynchronous work."""

from .budget import JOINT_RPM


def decide(
    prior,
    now,
    *,
    executing,
    already_funded,
    last_settled,
    direct_recent,
    direct_accepted,
    finish_budget=False,
):
    # An accepted file can release all 240 requests hours after its upload.
    # After grandfathered files drain, never put two files in the same possible
    # execution window. Keep 240 of the joint allowance free around a Batch.
    samples = [
        (t, n) for t, n in prior.get("direct_samples", []) if 0 <= now - t <= 420
    ]
    if direct_accepted is None:
        samples = []
    else:
        if samples and direct_accepted < samples[-1][1]:
            samples = []  # Counter belongs to a new consumer process.
        if not samples or now - samples[-1][0] >= 10:
            samples.append((now, direct_accepted))
    ready = bool(samples) and direct_accepted > 0
    rate = None
    if ready and now - samples[0][0] >= 240:
        rate = 60 * (direct_accepted - samples[0][1]) / (now - samples[0][0])
    prefer_direct = (
        ready
        and (rate is None or rate >= 150)
        and not already_funded
        and not finish_budget
    )
    recent_batch = last_settled is not None and now - last_settled < 65
    lend = bool(prefer_direct and not executing and not recent_batch)
    since = (
        None
        if lend
        else (
            prior.get("exclusive_off_since")
            if prior.get("policy") == "one-file-execution-v1" and not prior.get("lend")
            else None
        )
    )
    if not lend and (since is None or since > now):
        since = now
    allow = (
        not prefer_direct
        and not executing
        and not recent_batch
        and not lend
        and now - since >= 65
        and direct_recent <= JOINT_RPM - 240
    )
    return dict(
        policy="one-file-execution-v1",
        at=now,
        lend=lend,
        may_submit_one_batch=bool(allow),
        exclusive_off_since=since,
        direct_samples=samples,
        observed_direct_labels_per_min=rate,
        executing_files=int(executing),
        last_batch_settlement=last_settled,
    )
