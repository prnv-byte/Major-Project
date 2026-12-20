# Design.md — Visual Design System

## Theme Direction
Dark, technical, "privacy/cryptography" mood. It should feel like a security/crypto console, not a consumer fintech or health app. Calm and precise rather than flashy. Think: a quiet dashboard where a proof is being generated in the background.

The design system is shared by both domains (financial and medical). Domain-specific text (form fields, claim wording, titles, disclaimers) comes from the domain config, not from hardcoded strings in shared components.

## Color Palette

| Role | Color | Hex | Usage |
|---|---|---|---|
| Background (base) | Near-black navy | `#0B0E14` | App background |
| Surface | Dark slate | `#151A24` | Cards, panels |
| Primary accent | Teal/emerald | `#2DD4BF` | Local/on-device elements (matches "data never leaves device") |
| Secondary accent | Indigo/purple | `#7C6CF5` | Verifier / proof elements |
| Warning/error | Coral | `#F87171` | Errors, invalid proof states |
| Success | Soft green | `#4ADE80` | Verified / valid proof states |
| Text primary | Off-white | `#E5E7EB` | Main text |
| Text secondary | Muted gray | `#8B93A7` | Labels, helper text |
| Border/divider | Subtle gray | `#232838` | Card borders, dividers |

**Color logic:** teal = local/on-device (private) actions; indigo/purple = verifier/network actions. This mirrors the architecture diagram and lets the user tell "this is happening on my device" from "this just left my device" at a glance. Coral is reserved for errors and invalid states. The two domains share the same palette; they are told apart by label, not by color.

## Typography

| Use | Font | Notes |
|---|---|---|
| Headings / UI | Inter or Space Grotesk | Clean, modern geometric sans |
| Body text | Inter | Readable at small sizes |
| Proofs, hashes, JSON, code | JetBrains Mono or Fira Code | Monospace for anything cryptographic: proof hex, circuit output, keys |

**Sizing scale:** 12 / 14 / 16 / 20 / 28 / 36 px, with 1.4-1.6 line-height for body text.

## UI Patterns
- **Domain selector** at the top of the flow (Financial / Medical), shown as a segmented control. Changing it swaps the form fields, claim wording, disclaimer and verifier files, all read from the domain config.
- **Status indicators as a pipeline**, not a spinner: show discrete steps (Local Inference → Proof Generation → Verification) with checkmarks/progress per step. This reinforces that these are distinct, real cryptographic operations. The first two steps are teal (on this device); Verification is indigo.
- **Proof output in a monospace "console" card** (truncated hex/hash with a copy button) to make the ZK proof feel tangible.
- **Never show raw input data in a "sent" or "transmitted" context.** Reinforce the privacy guarantee with a small lock/shield icon or a "stays on this device" label next to the input form.
- **Disclaimer in both domains:** the result card shows the domain's note from the config, for example "Demonstration only. Not a credit decision." (financial) or "Demonstration only. Not a medical diagnosis." (medical).
- **Three distinct result states**, never just "verified":
  - ✕ Invalid proof (coral).
  - ✓ Verified, claim holds (green), with the domain's `claim_text_holds`.
  - ✓ Verified, claim does not hold (neutral, not an error), with the domain's `claim_text_fails`.
  A valid proof of "not below threshold" must never look like a pass.
- **Local prover unreachable:** if the local service cannot be reached, show a clear error state ("Local prover not reachable on this device") with a retry action, never a blank screen or endless spinner.
- Cards with subtle borders (`#232838`) and soft shadows, low-contrast surfaces, generous padding. Avoid clutter.
- Rounded corners: 8-12px for cards, 6px for buttons/inputs.

## Motion
- Subtle only: fade/slide transitions between pipeline steps (200-300ms ease-out). No heavy animation. This is a technical, trust-focused interface, not a marketing site.

## Accessibility
- Maintain WCAG AA contrast for text on dark backgrounds (off-white `#E5E7EB` on `#0B0E14`/`#151A24` passes comfortably).
- Don't rely on color alone for valid/invalid states. Pair with icons/text (✓ Verified / ✕ Invalid).
