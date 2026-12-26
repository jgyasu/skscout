{{ objname | escape | underline }}

.. currentmodule:: {{ module }}

.. autoclass:: {{ objname }}
{%- set shown = ["fit", "predict", "predict_proba", "decision_function"] | select("in", methods) | list %}
{%- if shown %}
   :members: {{ shown | join(", ") }}
{%- endif %}
