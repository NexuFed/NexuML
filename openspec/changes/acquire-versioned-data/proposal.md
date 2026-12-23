# Versioned data acquisition

NexuLibrary's NEX-254 AudioMNIST and Shakespeare inputs are public files
and archives rather than Hugging Face AudioSet streams. Add one reusable
HTTPS acquisition path that runs where the destination volume is mounted.
Dataset-specific URLs, preparation, storage policy and campaign admission
remain in NexuLibrary and NexuFL.
