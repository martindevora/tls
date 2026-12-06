Installation
=====================================

TLS can be installed conveniently using pip::

    pip install foldedleastsquares

If you have multiple versions of Python and pip on your machine, make sure to use pip3. Try::

    pip3 install foldedleastsquares


The latest version can be pulled from github::

    git clone https://github.com/martindevora/tls.git
    cd tls
    pip install .

If the command ``python`` does not point to Python 3 on your machine, you can try ``python3 -m pip install .``. If you don't have ``git`` on your machine, you can find installation instructions `here <https://git-scm.com/book/en/v2/Getting-Started-Installing-Git>`_.


Compatibility
------------------------

This fork is tested with Python 3.11 (the CI, ``tox -e py311-gha``, see ``docs/TESTING.md`` in the repository). It requires the pinned versions of NumPy, SciPy, numba and astropy of ``setup.py``.
