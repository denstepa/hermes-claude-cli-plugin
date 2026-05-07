"""Plugin-root pytest config.

The plugin's ``__init__.py`` is hermes' entry point — it uses relative
imports (``from .adapter ...``) that only resolve when hermes loads it
through ``importlib.util.spec_from_file_location`` with
``submodule_search_locations`` set to the plugin directory.

When pytest collects ``tests/`` it walks upward looking for
``__init__.py``-style packages and treats this directory as one, then
tries to import ``__init__.py`` as a plain module — the relative import
breaks because there's no parent package set up.

``collect_ignore`` tells pytest to skip the entry point during collection.
The actual integration tests in ``tests/test_patches.py`` exercise it via
hermes' real discovery path instead.
"""

collect_ignore = ["__init__.py"]
