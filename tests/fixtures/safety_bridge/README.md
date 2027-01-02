# Safety-bridge test fixtures

Every file here is **synthetic test data written for this test suite**. None of it is a
recording of a real OPERA, VEGA, Toxtree or OECD QSAR Toolbox run, and none of the numbers or
classes in it is a statement about the substance named beside it. The names are ordinary
cosmetic ingredients because the importers key on names, not because these are their values.

They exist so the parsing, gating and reporting path can be exercised in CI, where none of the
four tools can run: OPERA needs a multi-gigabyte MATLAB runtime, VEGA is a closed-source Java
application, Toxtree needs a jar and a JRE, and the Toolbox Web API only answers while the
Toolbox WebSuite is open on the same machine.

Any row these produce is marked `result_source=fixture`, and the report says in words that the
tool was not run for it. The column names and the wording of the assessment sentences follow the
real tools' documented formats, which is the only thing about these files that is meant to match
reality:

- OPERA: `<endpoint>_pred`, `<endpoint>_predRange`, `AD_<endpoint>`, `AD_index_<endpoint>`,
  `Conf_index_<endpoint>`, verified against `OPERA_Source_code/OPERA.m`.
- VEGA: an assessment sentence naming the applicability domain and a reliability word, with the
  applicability domain index beside it.
- Toxtree: the input columns plus a result column holding a Cramer class.
