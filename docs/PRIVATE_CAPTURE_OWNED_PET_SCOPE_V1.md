# Private capture owned-pet authority

The web standalone journal previously assumed GET /pets returned an array;
the API returns a paginated envelope and the route is a general directory.
The native library also used the general directory. Both now use the canonical
authenticated GET /pets/me endpoint and independently filter by the current
owner ID. The first bounded page is used, not a claim of exhaustive coverage.

The native picker does not silently substitute a different dog when a preferred
dog from Story is missing; even a sole remaining dog requires explicit selection.
Pet discovery requests are invalidated on unmount or supersession. Backend
ownership checks remain authoritative. This does not add account-bound upload
transport or persistent file staging; those are separate prerequisites.
