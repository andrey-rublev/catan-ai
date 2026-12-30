# Security

To report a security problem, use **[Report a vulnerability](https://github.com/andrey-rublev/catan-ai/security/advisories/new)**, which only the maintainer sees, rather than a public issue.

Worth knowing about how it works:

- The app's window talks to a server on your computer that only listens to your computer. Nothing is sent anywhere, and there is no account.
- Each seat in a game has a secret of its own, so one player can't see another's hand.
- The installer and the networks come from this repository's releases. The networks are checked against their SHA-256 before they're used.
