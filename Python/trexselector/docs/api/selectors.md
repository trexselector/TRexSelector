# Selectors and controls

## Selectors

The seven selectors of the package root, the classes that the guide pages use.

```{eval-rst}
.. autoclass:: trexselector.TRexSelector

.. autoclass:: trexselector.TRexDASelector

.. autoclass:: trexselector.TRexGVSSelector

.. autoclass:: trexselector.TRexTikhonovSelector

.. autoclass:: trexselector.TRexScreeningSelector

.. autoclass:: trexselector.TRexBiobankScreeningSelector

.. autoclass:: trexselector.TRexSPCASelector
```

## Controls, results and functions

The control and result classes, the enums and the functions of the selectors, as re-exported at the
package root. The module exports the seven selectors above as well, the same classes as at the package
root. The bindings of the C++ selector classes are private.

```{eval-rst}
.. automodule:: trexselector.trex_selector_methods.ad
   :imported-members:
   :exclude-members: TRexSelector, TRexDASelector, TRexGVSSelector, TRexTikhonovSelector, TRexScreeningSelector,
                     TRexBiobankScreeningSelector, TRexSPCASelector
```
