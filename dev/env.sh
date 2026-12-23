# source dev/env.sh   -> points this shell at the Solar dev database, never at 5433
export POSTGRES_SERVER=127.0.0.1 POSTGRES_PORT=5434 POSTGRES_USER=dev POSTGRES_PASSWORD=dev
export POSTGRES_DB=my_website POSTGRES_SCHEMA=studio ENVIRONMENT=development
export SOLAR_GATEWAY_URL=http://127.0.0.1:8013
