# System architecture

The native stack has a shared SSP parser and paper PI engine, optimized PE, and a router with preprocessing and certified final stages. A verified snapshot passes the same witness and valid bounds to each comparison arm. PI inference uses the exported models inside the native candidate loop. The archived evaluation associates each original with its preprocessing, routes and measured arms. The reviewer scripts reconstruct time and proof summaries from those records. [Algorithms](ALGORITHMS.md) · [Source audit](SOURCE_AUDIT.md)

Data flow for the training study is normalized original → preprocessing → published PI trajectory → complete Depth-1 cost vectors → model fit and native export. The test path is frozen original → common snapshot → measured matched arms → frozen policy reconstruction.
