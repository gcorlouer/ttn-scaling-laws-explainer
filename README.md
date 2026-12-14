# Do tree tensor networks learn a hierarchy the way deep networks do?

Explainer page for an experiment on the Random Hierarchy Model. It compares how four
models learn the levels of a hierarchy: a tree tensor network, a deep ReLU network wired
along the same tree, that network with frozen features (the lazy regime), and a ReLU
network with one hidden layer.

* **Page:** <https://gcorlouer.github.io/ttn-scaling-laws-explainer/> (`index.html`, one
  self-contained file with interactive figures).
* **Report:** [`report.pdf`](report.pdf), with every table, the deviations from the
  protocol and the incidents of the runs.
* **Protocol:** [`PROTOCOL.md`](PROTOCOL.md), the criteria written before the runs.

The three documents are copies. They are built in the research repository
`gcorlouer/scaling_laws_ttns`, which holds the code and the results of every run.
`PROTOCOL.md` is the file of that repository as committed on 11 December 2026 (commit
`bc89bc9`), unchanged; its links to other files of that repository do not resolve here.
