
# Orbit Database Files

This directory contains the three databases required by the official SpOC 4
Luna Tomato Advertising evaluator:

- `db_dro.txt`: distant retrograde orbit family.
- `db_lyap.txt`: Lyapunov orbit family.
- `db_axial.txt`: axial orbit family.

The files are loaded directly by `src/lta_udp.py`. They should remain in this
directory and retain their comma-separated text format.

Source: European Space Agency SpOC 4 Luna Tomato Advertising challenge.
See the package-level `NOTICE.md` for the challenge URL and provenance.
