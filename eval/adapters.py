"""
Glue to a model provider, for the benches.

It lives here and not in the package because the package never calls a model:
not when a turn is added, not when a view is composed. Everything it does is a
regex, a counter and some arithmetic. This file exists so the benches can ask
Haiku for an answer and Sonnet for a verdict, and it would be misleading to
ship it alongside code that has nothing to call.
"""

from __future__ import annotations


def aichain(model_name: str = "claude-sonnet-4-6", *, temperature: float = 0.0,
            **kwargs):
    """
    Return a `complete(messages) -> str` backed by a yait-aichain model.

    Temperature defaults to 0. Segmentation is a compiler: recompiling the same
    log must give the same themes, or a memory changes shape every time it is
    rebuilt and no measurement of it means anything.
    """
    from yait_aichain import Model, Skill

    options = dict(kwargs.pop("options", None) or {})
    options.setdefault("temperature", temperature)
    model = Model(model_name, options=options, **kwargs)

    def complete(messages: list) -> str:
        skill = Skill(model=model, input={"messages": messages})
        result = skill.run()
        return str(result.output if hasattr(result, "output") else result)

    return complete
