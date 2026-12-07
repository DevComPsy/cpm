# Examples

Worked examples of cpm applied to research questions.
Each example is self-contained, but assumes you know the basics from the {doc}`/tutorials/index`.

::::{grid} 1 2 2 3
:gutter: 3
:class-container: example-gallery

:::{grid-item-card} Blocking with Bush–Mosteller and Rescorla–Wagner
:link: blocking
:link-type: doc
:img-top: ../_static/thumbnails/blocking.png

{bdg-primary-line}`Associative learning`
^^^
Why does a cue learned in compound with a pretrained cue gain so little strength? Two classic learning rules give different answers.
+++
{bdg-success}`Beginner` {bdg-light}`15 min`
:::

:::{grid-item-card} Fitting causal ratings in a blocking experiment
:link: blocking-ratings
:link-type: doc
:img-top: ../_static/thumbnails/blocking-ratings.png

{bdg-primary-line}`Associative learning`
^^^
Fit both learning rules to the ratings of a human blocking experiment, and recreate the finding of Spicer et al. (2021) that novel cues need an intermediate starting strength.
+++
{bdg-warning}`Intermediate` {bdg-light}`25 min`
:::

:::{grid-item-card} Model-based and model-free control in the two-step task
:link: two-step-task
:link-type: doc
:img-top: ../_static/thumbnails/two-step-task.png

{bdg-primary-line}`Reinforcement learning`
^^^
Simulate model-based and model-free agents, recover their parameters, and replicate the adult data of Smid et al. (2022).
+++
{bdg-danger}`Advanced` {bdg-light}`45 min`
:::

:::{grid-item-card} Information gathering and impatience
:link: information-gathering
:link-type: doc
:img-top: ../_static/thumbnails/information-gathering.png

{bdg-primary-line}`Decision making`
^^^
How much evidence do people gather before deciding? Simulate agents that become impatient early or late, recover their parameters, and fit the example participants of the authors' toolbox.
+++
{bdg-warning}`Intermediate` {bdg-light}`25 min`
:::

:::{grid-item-card} Metacognitive efficiency with meta-d′
:link: meta-d
:link-type: doc
:img-top: ../_static/thumbnails/meta-d.png

{bdg-primary-line}`Metacognition`
^^^
Estimate how well confidence ratings track the accuracy of perceptual decisions.
+++
{bdg-warning}`Intermediate` {bdg-light}`20 min`
:::

:::{grid-item-card} Information-theoretic metacognition with meta-I
:link: meta-i
:link-type: doc
:img-top: ../_static/thumbnails/meta-i.png

{bdg-primary-line}`Metacognition`
^^^
Measure how much information confidence ratings carry about decision accuracy, using meta-I (Dayan, 2023).
+++
{bdg-warning}`Intermediate` {bdg-light}`25 min`
:::
::::

```{toctree}
:hidden:
:caption: Associative learning

blocking
blocking-ratings
```

```{toctree}
:hidden:
:caption: Reinforcement learning

two-step-task
```

```{toctree}
:hidden:
:caption: Decision making

information-gathering
```

```{toctree}
:hidden:
:caption: Metacognition

meta-d
meta-i
```
