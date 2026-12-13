# End-to-end attack

The full chain against a real third-party site. The attacker page loads a victim page
cross-origin, runs the compiled classifier over it as a `backdrop-filter`, and produces a
class decision per frame.

## Running

Open the end-to-end URL it prints. Pick a frame and press Go. The result is published as
`window.__e2eResult` and printed to the console as a line beginning `E2E151_RESULT`.

Nothing here reads from disk. The victim is fetched from a separate origin over the network,
which is what makes the arrangement cross-origin; the attacker page cannot read those pixels.
Pass `?replicaBase=<origin>` to point at a different victim host.

## Contents

| File | Role |
|---|---|
| `index.html` | reviewer entry point: frame selection and result banner |
| `cnn.html` | the generated filter graph and the victim frame |

## Requirements

Chrome with GPU compositing, and a network connection for the victim origin. The page
adapts to the display's device pixel ratio at runtime, so no particular ratio is required.
