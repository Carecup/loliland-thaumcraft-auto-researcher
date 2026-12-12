"""Plan one discovery at a time because the table reorders after each unlock."""


def nextDiscovery(recipes: dict[str, list[str]], counts: dict[str, int]) -> list[str]:
    """Return known crafts in execution order followed by one new aspect."""
    best = []
    for target, ingredients in recipes.items():
        if target in counts or len(ingredients) != 2:
            continue
        stock = counts.copy()
        steps = []

        def consume(name, visiting):
            if name not in stock or name in visiting:
                return False
            if stock[name] > 0:
                stock[name] -= 1
                return True
            pair = recipes.get(name, ())
            if len(pair) != 2 or not all(consume(part, visiting | {name}) for part in pair):
                return False
            # The newly made unit is consumed immediately by its parent.
            steps.append(name)
            return True

        if all(consume(part, set()) for part in ingredients):
            steps.append(target)
            if not best or len(steps) < len(best):
                best = steps
            if len(best) == 1:
                break
    return best
