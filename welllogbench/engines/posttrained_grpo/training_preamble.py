def build_user_preamble(
    formation_type: str,
    question: str,
    formation: str,
    unit: str,
    comparison_units: str,
) -> str:
    if formation_type == "single":
        return question
    if formation_type == "multi":
        return (
            f"You are an expert petrophysicist. You are analyzing **well: {unit}** in formation "
            f"**{formation}** to help answer the following **multi-well question**.\n"
            f"Your analysis for {unit} will later be combined with analyses from the other wells:\n\n"
            f"Q: {question}\n\n"
            f"**YOUR TASK:**\n"
            f"Analyze **{unit}** in a self-contained manner that will be relevant for answering the "
            f"multi-well question above. Highlight any **data gaps or quality issues** that will matter "
            f"when this well is compared to the others in {comparison_units}."
        )
    return (
        f"You are an expert petrophysicist. You are analyzing **formation: {unit}** to help answer "
        f"the following **cross-formation question**.\n"
        f"Your analysis for {unit} will later be combined with analyses from the other formations:\n\n"
        f"Q: {question}\n\n"
        f"**YOUR TASK:**\n"
        f"Analyze **{unit}** in a self-contained manner that will be relevant for answering the "
        f"cross-formation question above. Highlight any **data gaps or quality issues** that will "
        f"matter when this formation is compared to the others in {comparison_units}."
    )
