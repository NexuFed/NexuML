# Design

Stream to a bounded staging directory on the destination filesystem. Preserve
the original bytes and observed SHA-256, check a caller-supplied digest where
available, and extract only regular files in the requested archive subtree.
Publish the source, extraction and provenance together, refusing to replace
an existing version. One neighboring directory owns acquisition for that
destination. A normal failure releases it; after a killed process, clear
only that attempt's lock and staging directory after confirming termination.

The caller proves its mount and access first. NexuML 0.2.1's existing model
package and NumPy dataset export APIs remain the shared export contract.
