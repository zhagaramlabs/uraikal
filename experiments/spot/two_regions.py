"""Run a spot.py command, or a script that imports spot (peek.py), across two Nebius regions. Phase d5 used it:
bpb-d5-0 (extended arm) lived in eu-west1 and bpb-d5-1 (stock arm) in us-central1, so each waited on its own
region's price. New machines are created in us-central1; listing, watch, push and delete see both projects
(instance ids are global). The project and subnet ids come from .env (NEBIUS_PROJECT_EU_WEST1,
NEBIUS_PROJECT_US_CENTRAL1, NEBIUS_SUBNET_US_CENTRAL1), kept out of this public repo.
spot.py's standing $0.99 ceiling stays in effect unless explicitly overridden with --max-price (and
--allow-above-ceiling when raising above $0.99).
Run from uraikal/: python3 experiments/spot/two_regions.py up d5 2 --gpu h200 | watch d5 | experiments/spot/peek.py d5"""
import runpy
import sys
import time
from decimal import Decimal, InvalidOperation
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spot

_DENY_REFUSAL = ("quota", "unauthenticated", "permission", "unauthorized", "forbidden", "invalid", "not found")
_PRICE_OR_CAPACITY = ("price", "pricing", "capacity", "resource_exhausted", "insufficient", "no available", "blocked")


def is_start_refusal(msg: str) -> bool:
    """True only for Nebius pricing/capacity refusals, never auth, quota, or bad-config errors."""
    low = msg.lower()
    if any(k in low for k in _DENY_REFUSAL):
        return False
    return any(k in low for k in _PRICE_OR_CAPACITY)


def parse_price_args(argv: list[str]) -> tuple[Decimal | None, bool, list[str]]:
    """Strip --max-price and --allow-above-ceiling from argv before forwarding the rest."""
    max_price, allow_above, rest = None, False, []
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--allow-above-ceiling":
            allow_above = True
            i += 1
        elif arg == "--max-price" or arg.startswith("--max-price="):
            raw = arg.split("=", 1)[1] if "=" in arg else (argv[i + 1] if i + 1 < len(argv) else "")
            if not raw:
                sys.exit("--max-price requires a value")
            try:
                max_price = Decimal(raw)
            except InvalidOperation:
                sys.exit(f"invalid --max-price: {raw!r}")
            i += 1 if "=" in arg else 2
        else:
            rest.append(arg)
            i += 1
    return max_price, allow_above, rest


def apply_price(max_price: Decimal | None, allow_above: bool = False) -> None:
    """Keep spot's $0.99 ceiling by default; require --allow-above-ceiling to exceed it."""
    if max_price is None:
        return
    if max_price <= 0:
        sys.exit(f"--max-price must be positive, got {max_price}")
    if max_price > spot.CEILING and not allow_above:
        sys.exit(f"refusing --max-price ${max_price}/GPU-h above ${spot.CEILING} ceiling without --allow-above-ceiling")
    if max_price > spot.CEILING:
        spot.CEILING = max_price
    spot.MAX_PRICE = max_price


def make_start_or_skip(nebius_fn):
    def start_or_skip(*args):
        """watch: one start refused on price/capacity must not end the pass for the other region's machine."""
        try:
            return nebius_fn(*args)
        except SystemExit as err:
            if args[:3] != ("compute", "instance", "start") or not is_start_refusal(str(err)):
                raise
            print(time.strftime("%H:%M"), "start refused:", args[-1], str(err)[-120:].replace("\n", " "), flush=True)
            return {}
    return start_or_skip


def configure(max_price: Decimal | None = None, allow_above: bool = False) -> None:
    apply_price(max_price, allow_above)
    base = spot.env
    west, central = base()["NEBIUS_PROJECT_EU_WEST1"], base()["NEBIUS_PROJECT_US_CENTRAL1"]
    spot.env = lambda: {**base(), "NEBIUS_PROJECT": central, "NEBIUS_SUBNET": base()["NEBIUS_SUBNET_US_CENTRAL1"]}
    spot.machines = lambda phase: [m for p in (west, central)
                                   for m in spot.nebius("compute", "instance", "list", "--parent-id", p).get("items", [])
                                   if m["metadata"]["name"].startswith(f"bpb-{phase}-")]
    spot.nebius = make_start_or_skip(spot.nebius)


def main():
    max_price, allow_above, rest = parse_price_args(sys.argv[1:])
    if not rest:
        sys.exit("usage: two_regions.py [--max-price X [--allow-above-ceiling]] <spot args | script.py ...>")
    configure(max_price, allow_above)
    if rest[0].endswith(".py"):
        sys.argv = rest
        runpy.run_path(sys.argv[0], run_name="__main__")  # its `import spot` gets this patched module
    else:
        sys.argv = [sys.argv[0], *rest]
        spot.main()


if __name__ == "__main__":
    main()
