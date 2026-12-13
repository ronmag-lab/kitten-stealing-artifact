# Cross-origin inference

The compiled network is applied as a `backdrop-filter` over a cross-origin `<iframe>`. The
attacker page cannot read those pixels, so nothing is read back: the signal is how long the
browser takes to converge after the filter chain is released, measured with
`requestAnimationFrame`.

## Running
Open the cross-origin URL it prints. Nothing here reads from disk; the victim is fetched
from a separate origin over the network. Pass `?replicaBase=<origin>` to point at a different
victim host.

## Requirements
Google Chrome with network connection for the victim origin. 
The page adapts to the display's device pixel ratio at runtime.
