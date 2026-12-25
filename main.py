#!/usr/bin/env python3
"""Selective pump.fun paper-trading bot for the agent-fun/replay/v2 protocol.

Idea in one breath: most fresh mints are noise or a rug waiting for a
victim, so this bot only buys tokens that already have real SOL in the
curve, a crowd of different buyers pushing the same way, and no sign
the creator is dumping. It sizes small, cuts losers fast, and lets a
winner run behind a trailing stop instead of grabbing the first green
candle and calling it a day.

Protocol: newline-delimited JSON on stdin (hello, batch..., done),
one reply line per batch on stdout echoing the batch seq.
"""

import json
import sys
from collections import deque

LAMPORTS = 1_000_000_000

# --- entry filters -------------------------------------------------------
MIN_AGE_SEC = 15            # younger than this is pure coin-flip territory
MAX_AGE_SEC = 60 * 60       # after this the first move is long gone
MIN_REAL_SOL = 4.0          # real SOL reserves: thin curves rug/slip hard
MAX_REAL_SOL = 82.0         # right at graduation the curve is about to end
WINDOW_SEC = 90             # flow window we judge momentum on
MIN_BUYS = 5
MIN_UNIQUE_BUYERS = 4
MIN_NET_INFLOW_SOL = 0.35
MIN_BUY_SELL_RATIO = 1.5
MAX_SINGLE_BUYER_SHARE = 0.50   # one wallet doing all the buying = bait
MIN_WINDOW_GAIN = 0.02      # price must actually be moving up...
MAX_WINDOW_GAIN = 0.60      # ...but not already vertical (we'd be exit liquidity)
MAX_CREATOR_SELL_SOL = 0.05

# --- sizing / risk -------------------------------------------------------
MAX_POSITIONS = 5
STRONG_SIZE_SOL = 0.22
OK_SIZE_SOL = 0.05
STOP_LOSS = -0.08           # cut it, no arguing with the tape
HARD_TAKE_PROFIT = 0.40
TRAIL_ARM = 0.18            # trailing stop wakes up after +18%
TRAIL_GAP = 0.10            # ...and sells 10% below the best mark seen
TIME_STOP_SEC = 8 * 60      # flat after 8 minutes means the idea was wrong
TIME_STOP_MIN_GAIN = 0.05
LIQUIDITY_DROP_EXIT = 0.28  # real reserves bleeding out = get out now
COOLDOWN_SEC = 20 * 60      # never re-enter a mint we just left
SESSION_SEC = 6 * 3600
NO_NEW_BUYS_AFTER = SESSION_SEC - 18 * 60
FLATTEN_AFTER = SESSION_SEC - 4 * 60
TARGET_DISTINCT = 24        # guardrail wants >=20 distinct mints traded


class Mint:
    __slots__ = ("born", "creator", "trades", "real_sol", "price",
                 "creator_sold", "complete")

    def __init__(self, born, creator):
        self.born = born
        self.creator = creator
        self.trades = deque()       # (ts, is_buy, sol, user, price)
        self.real_sol = 0.0
        self.price = 0.0
        self.creator_sold = 0.0
        self.complete = False


class Bot:
    def __init__(self):
        self.mints = {}
        self.positions = {}         # mint -> dict(entry_ts, peak, real_sol_in)
        self.pending = set()        # mints with an order in flight
        self.cooldown_until = {}
        self.traded = set()
        self.order_no = 0
        self.start_ts = None
        self.cash = 10 * LAMPORTS

    # -- bookkeeping ------------------------------------------------------
    def note_trade(self, ev):
        mint = ev["mint"]
        ts = int(ev["timestamp"])
        m = self.mints.get(mint)
        if m is None:
            m = self.mints[mint] = Mint(ts, ev.get("creator", ""))
        vt = int(ev["virtual_token_reserves"])
        vq = int(ev["virtual_sol_reserves"])
        if vt > 0:
            m.price = vq / vt
        m.real_sol = int(ev["real_sol_reserves"]) / LAMPORTS
        sol = int(ev["sol_amount"]) / LAMPORTS
        m.trades.append((ts, bool(ev["is_buy"]), sol, ev["user"], m.price))
        while m.trades and ts - m.trades[0][0] > WINDOW_SEC + 30:
            m.trades.popleft()
        if not ev["is_buy"] and ev["user"] == m.creator:
            m.creator_sold += sol
        return ts

    def note_create(self, ev):
        ts = int(ev["timestamp"])
        m = self.mints.get(ev["mint"])
        if m is None:
            self.mints[ev["mint"]] = Mint(ts, ev.get("creator", ""))
        else:
            m.born = min(m.born, ts)
            m.creator = ev.get("creator", m.creator)
        return ts

    # -- entry scoring ----------------------------------------------------
    def looseness(self, now):
        """0 = full strictness. Rises only if we are behind the pace
        needed to trade enough distinct mints before the session ends,
        so a quiet tape cannot leave us failing the distinct-mint
        guardrail with a perfect, empty record."""
        if self.start_ts is None:
            return 0.0
        elapsed = max(0, now - self.start_ts)
        pace = TARGET_DISTINCT * elapsed / SESSION_SEC
        behind = pace - len(self.traded)
        if behind <= 0:
            return 0.0
        return min(1.0, behind / 6.0)

    def entry_score(self, mint, m, now):
        """Return position size in SOL, or 0 for 'not touching that'."""
        age = now - m.born
        if age < MIN_AGE_SEC or age > MAX_AGE_SEC:
            return 0.0
        if m.complete or m.creator_sold > MAX_CREATOR_SELL_SOL:
            return 0.0
        if not (MIN_REAL_SOL <= m.real_sol <= MAX_REAL_SOL):
            return 0.0
        if now < self.cooldown_until.get(mint, 0):
            return 0.0

        loose = self.looseness(now)
        buys = sells = 0
        buy_sol = sell_sol = 0.0
        buyers = {}
        first_price = None
        for ts, is_buy, sol, user, price in m.trades:
            if now - ts > WINDOW_SEC:
                continue
            if first_price is None and price > 0:
                first_price = price
            if is_buy:
                buys += 1
                buy_sol += sol
                buyers[user] = buyers.get(user, 0.0) + sol
            else:
                sells += 1
                sell_sol += sol
        if first_price is None or m.price <= 0:
            return 0.0
        gain = m.price / first_price - 1.0

        min_buys = MIN_BUYS - int(4 * loose)
        min_unique = MIN_UNIQUE_BUYERS - int(3 * loose)
        min_inflow = MIN_NET_INFLOW_SOL * (1.0 - 0.45 * loose)
        min_ratio = MIN_BUY_SELL_RATIO * (1.0 - 0.35 * loose)
        if buys < min_buys or len(buyers) < min_unique:
            return 0.0
        if buy_sol - sell_sol < min_inflow:
            return 0.0
        if buy_sol < min_ratio * max(sell_sol, 0.05):
            return 0.0
        if buyers and max(buyers.values()) > MAX_SINGLE_BUYER_SHARE * buy_sol:
            return 0.0
        if not (MIN_WINDOW_GAIN <= gain <= MAX_WINDOW_GAIN):
            return 0.0

        strong = (len(buyers) >= 10 and buy_sol - sell_sol >= 2.0
                  and m.real_sol >= 22.0 and gain <= 0.45)
        size = STRONG_SIZE_SOL if strong else OK_SIZE_SOL
        if m.real_sol < 14.0:
            # Thin curve: the flow can be real and still vanish in one
            # sell, so these only ever get a probe-sized ticket. They
            # keep the distinct-mint count honest without letting a
            # rug-sized hole into the book.
            size = min(size, 0.035)
        # Never take more than ~0.9% of the real reserve in one order:
        # the cap is 1%, and our own fill should not move the price
        # against us more than the idea is worth.
        size = min(size, 0.009 * m.real_sol)
        return size if size >= 0.03 else 0.0

    # -- exits --------------------------------------------------------------
    def exit_reason(self, mint, pos, account_pos, now):
        m = self.mints.get(mint)
        if m is None or m.price <= 0:
            return None
        tokens = int(account_pos["token_amount"])
        cost = int(account_pos["cost_lamports"])
        if tokens <= 0 or cost <= 0:
            return None
        avg_cost_price = cost / tokens
        gain = m.price / avg_cost_price - 1.0
        pos["peak"] = max(pos["peak"], gain)

        if m.complete:
            return "complete"
        if m.creator_sold > MAX_CREATOR_SELL_SOL:
            return "creator-dump"
        if pos["real_sol_in"] > 0 and \
                m.real_sol < pos["real_sol_in"] * (1.0 - LIQUIDITY_DROP_EXIT):
            return "liquidity-bleed"
        recent_buy = sum(s for ts, b, s, u, p in m.trades
                         if b and now - ts <= 45)
        recent_sell = sum(s for ts, b, s, u, p in m.trades
                          if not b and now - ts <= 45)
        if recent_sell > 0.8 and recent_sell > 1.6 * max(recent_buy, 0.05) \
                and gain < TRAIL_ARM:
            return "sell-pressure"
        if gain <= STOP_LOSS:
            return "stop-loss"
        if gain >= HARD_TAKE_PROFIT:
            return "take-profit"
        if pos["peak"] >= TRAIL_ARM and gain <= pos["peak"] - TRAIL_GAP:
            return "trailing-stop"
        held = now - pos["entry_ts"]
        if held >= TIME_STOP_SEC and gain < TIME_STOP_MIN_GAIN:
            return "time-stop"
        if self.start_ts is not None and now - self.start_ts >= FLATTEN_AFTER:
            return "session-end"
        return None

    # -- main loop ----------------------------------------------------------
    def handle_batch(self, msg):
        now = None
        touched = []
        for ev in msg.get("events", []):
            kind = ev.get("event")
            if kind == "TradeEvent":
                now = self.note_trade(ev)
                touched.append(ev["mint"])
            elif kind == "CreateEvent":
                now = self.note_create(ev)
            elif kind == "CompleteEvent":
                m = self.mints.get(ev["mint"])
                if m is not None:
                    m.complete = True
                now = int(ev["timestamp"])
        for mark in msg.get("marks", []):
            m = self.mints.get(mark["mint"])
            if m is None:
                continue
            vt = int(mark["virtual_token_reserves"])
            vq = int(mark["virtual_quote_reserves"])
            if vt > 0:
                m.price = vq / vt
            m.real_sol = int(mark["real_quote_reserves"]) / LAMPORTS
        if now is None:
            # No events this batch; keep the last clock we saw so time
            # stops still fire on marks-only batches.
            now = self.last_now if hasattr(self, "last_now") else 0
        self.last_now = now
        if self.start_ts is None and now:
            self.start_ts = now

        account = msg.get("account", {})
        self.cash = int(account.get("cash_lamports", self.cash))
        held = {p["mint"]: p for p in account.get("positions", [])}

        for fill in msg.get("fills", []):
            self.pending.discard(fill["mint"])
            if fill["status"] == "filled" and fill["side"] == "buy":
                self.traded.add(fill["mint"])
                m = self.mints.get(fill["mint"])
                self.positions.setdefault(fill["mint"], {
                    "entry_ts": now, "peak": 0.0,
                    "real_sol_in": m.real_sol if m else 0.0})
            if fill["status"] == "filled" and fill["side"] == "sell":
                self.positions.pop(fill["mint"], None)
                self.cooldown_until[fill["mint"]] = now + COOLDOWN_SEC

        orders = []

        # Exits first: freeing a slot and banking a result beats
        # hunting for the next shiny mint.
        for mint, account_pos in held.items():
            pos = self.positions.setdefault(mint, {
                "entry_ts": now, "peak": 0.0,
                "real_sol_in": self.mints[mint].real_sol
                if mint in self.mints else 0.0})
            if mint in self.pending:
                continue
            if self.exit_reason(mint, pos, account_pos, now):
                self.order_no += 1
                orders.append({
                    "side": "sell",
                    "client_id": f"sell-{self.order_no}",
                    "mint": mint,
                    "token_amount": account_pos["token_amount"],
                    "max_slippage_bps": 900,
                })
                self.pending.add(mint)

        # Entries: only mints that traded in this batch can have just
        # crossed the flow thresholds, so only they are scored.
        open_slots = MAX_POSITIONS - len(held) - \
            sum(1 for o in orders if o["side"] == "buy")
        session_age = now - self.start_ts if self.start_ts else 0
        if open_slots > 0 and session_age < NO_NEW_BUYS_AFTER:
            candidates = []
            for mint in dict.fromkeys(touched):
                if mint in held or mint in self.pending:
                    continue
                m = self.mints.get(mint)
                if m is None:
                    continue
                size = self.entry_score(mint, m, now)
                if size > 0:
                    candidates.append((size, mint))
            candidates.sort(reverse=True)
            for size, mint in candidates[:open_slots]:
                lamports = int(size * LAMPORTS)
                if lamports > self.cash * 0.25 or lamports < 30_000_000:
                    continue
                self.order_no += 1
                orders.append({
                    "side": "buy",
                    "client_id": f"buy-{self.order_no}",
                    "mint": mint,
                    "quote_lamports": str(lamports),
                    "max_slippage_bps": 600,
                })
                self.pending.add(mint)
                self.cash -= lamports
                if len(orders) >= 16:
                    break

        # Prune dead mints so a 6-hour tape does not grow without bound.
        if len(self.mints) > 4000:
            stale = [k for k, m in self.mints.items()
                     if k not in held and now - m.born > MAX_AGE_SEC + 600]
            for k in stale:
                del self.mints[k]

        return {"type": "reply", "seq": msg["seq"], "orders": orders[:16]}


def main():
    bot = Bot()
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        if msg.get("type") == "batch":
            reply = bot.handle_batch(msg)
            out.write(json.dumps(reply) + "\n")
            out.flush()
        elif msg.get("type") == "done":
            break
        # "hello" needs no reply; the first batch starts the clock.


if __name__ == "__main__":
    main()
