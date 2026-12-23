# Digital twin

`component-map.json` is the contract between the CAD model and the data: which parts belong to
which monitored component, where its label sits and how it moves in the exploded view. The
interface (`frontend/src/twin`) reads it, and `tests/test_contracts.py` checks it against both the
GLB file and the component list used by the models.
