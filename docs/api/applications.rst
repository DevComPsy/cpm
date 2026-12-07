cpm.applications
================

.. currentmodule:: cpm.applications

Ready-made models from the literature. Most are subclasses of
:class:`~cpm.generators.Wrapper`, so they can be simulated and fitted like any
model you build yourself. They compute all trials of a participant at once, and
are compiled with numba if it is installed; see :doc:`/how-to/fast-session-models`.

Reinforcement learning
----------------------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   reinforcement_learning.RLRW
   reinforcement_learning.HybridMBMF

Decision making
---------------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   decision_making.PTSM
   decision_making.PTSM1992
   decision_making.PTSM2025

Information gathering
---------------------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   information_gathering.BayesianInformationGathering

Metacognition
-------------

.. autosummary::
   :toctree: generated/
   :nosignatures:

   signal_detection.EstimatorMetaD
   signal_detection.fit_metad
   signal_detection.metad_nll
   metainformation_theoretic.EstimatorMetaI
   metainformation_theoretic.fit_metaI
   metainformation_theoretic.metaI_d_prime
