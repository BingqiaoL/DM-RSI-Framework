"""dgen: Data Generation RSI for a trained decision model.

Failure-driven training data: diagnose the model's failures on held-out labelled rows, group them into weakness
types, generate rows aimed at them (recipes), check and filter those rows, build the training file, and compare the
retrained model with the old one (val to choose, test once at the end). It never trains or scores a model itself.
See ../SKILL.md.
"""

__version__ = "0.3.0"   # Skill 0.3
