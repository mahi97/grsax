# run-gc-demo

Bring up the official SSL Game Controller demo profile.

This profile is intended for Linux/WSL Docker because it uses host networking so
`grsax` can receive the standard `SSL_Referee` feed on `224.5.23.1:10003`.

```bash
docker compose --profile gc up --build grsax-gc ssl-game-controller
```

After startup:

- grsax GUI: `http://localhost:8080`
- GC UI: `http://localhost:8081`
