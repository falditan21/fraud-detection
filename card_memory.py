"""Memory clues: facts from the same card's earlier payments."""


def memory_clues(history, card, time, amount):
    """Return clues from the card's past, then remember this payment."""
    if card not in history:
        history[card] = {"count": 0, "total": 0.0, "times": []}
    past = history[card]

    recent = [t for t in past["times"] if time - t <= 3600]  # past hour
    if past["count"] == 0:
        usual = float("nan")  # blank: no history yet
    else:
        usual = past["total"] / past["count"]

    clues = {
        "past_count": past["count"],
        "past_hour": len(recent),
        "usual_amount": usual,
        "amount_vs_usual": amount / usual,
    }

    # Remember this payment only after the clues are worked out.
    past["count"] = past["count"] + 1
    past["total"] = past["total"] + amount
    recent.append(time)
    past["times"] = recent
    return clues


if __name__ == "__main__":
    history = {}
    payments = [("10:00", 36000, 20), ("14:00", 50400, 30), ("14:05", 50700, 25), ("14:07", 50820, 900)]
    for clock, seconds, amount in payments:
        print(clock, amount, memory_clues(history, "card A", seconds, amount))
