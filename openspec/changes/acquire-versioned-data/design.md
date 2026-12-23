# Design

Stream to a bounded, uncommitted version directory on the destination filesystem. Preserve
the original bytes and observed SHA-256, check a caller-supplied digest where
available, and extract only regular files in the requested archive subtree.
Publish the provenance marker last; readers treat a directory without it as
incomplete. SeaweedFS did not preserve all entries after a bulk directory
rename, so leave large files at their original paths and rename only the
small marker. Refuse to replace an existing version. One neighboring
directory owns acquisition for that destination. A normal failure releases
it; recover a killed attempt only after confirming termination.

The caller proves its mount and access first. NexuML 0.2.1's existing model
package and NumPy dataset export APIs remain the shared export contract.
