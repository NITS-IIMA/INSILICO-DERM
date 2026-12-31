# Synthetic stand-ins for gnina output

**These files are not recordings of a gnina run.** They are hand-written test data: the lines
`gnina.parse_gnina_output` reads, with values chosen to exercise the parser and the code
downstream of it. The numbers are invented and say nothing about any real molecule or target.

They exist because gnina is distributed only as a GitHub release binary built against CUDA, or
as a container image. It is on neither PyPI nor conda-forge, so no CI runner can install it and
no test may try to fetch it. Without a stand-in, the parser, the result plumbing, the warning
text and the report table would all be untested everywhere the binary is absent, which is every
CI runner and most workstations.

A result produced from one of these is marked `result_source=fixture` in the `cnn_rescoring`
table, and `gnina_warnings` says in the report that the number was read rather than computed,
so a stand-in value cannot be mistaken for a prediction about the pose.

File naming: `<ligand>__<target>_pose<rank>.gnina.txt`, with spaces and slashes in the names
replaced by underscores, which is what `gnina.rescore_poses_cnn` looks for. A file without the
`_pose<rank>` suffix is used for any pose rank of that ligand and target.
