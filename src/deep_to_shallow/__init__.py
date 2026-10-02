from deep_to_shallow.checkpoint_compat import register_checkpoint_modules
from deep_to_shallow.paths import register_omegaconf_resolvers

register_omegaconf_resolvers()
# lets torch.load resolve classes pickled when models/ sat at the repo root
register_checkpoint_modules()
