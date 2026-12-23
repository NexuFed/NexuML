## ADDED Requirements

### Requirement: Versioned source acquisition

The acquisition command SHALL preserve source bytes, provenance and any
selected regular archive entries on the destination filesystem. It SHALL
reject an invalid digest, oversized payload, unsafe archive path, or
changed identity at an existing version.

#### Scenario: An existing source is requested again

- **WHEN** the URL, revision and source digest match the existing receipt and bytes
- **THEN** the command returns that receipt without downloading or overwriting the source.
