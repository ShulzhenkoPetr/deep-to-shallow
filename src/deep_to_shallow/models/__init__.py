"""Architecture definitions referenced by pickled checkpoints.

Importable as ``models`` as well, via deep_to_shallow.checkpoint_compat - the
name that checkpoints saved before this package moved under src/ record.

Most of these modules are imported by nothing in this package, and that is not
dead code: ``torch.save(model)`` records a class's import path, so every
architecture a Reference checkpoint might contain has to remain resolvable for
``torch.load`` to work. Deleting one breaks loading checkpoints that use it.
"""
