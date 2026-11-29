# API and Rate Limits

## Authentication

API requests are authenticated with a bearer token. Create tokens from Settings > Developer > API Tokens. Tokens can be scoped to read-only or read-write and can be given an expiry date.

## Rate limits

The Starter plan allows 60 requests per minute. The Team plan allows 600 requests per minute. Enterprise limits are set per contract. When the limit is exceeded the API returns HTTP 429 with a Retry-After header giving the number of seconds to wait.

## Error codes

Error NW-4031 means the token does not have permission for the requested project. Error NW-4290 means the rate limit was exceeded. Error NW-5003 means a temporary backend problem; retry with exponential backoff.

## Webhooks

Webhooks are signed with an HMAC-SHA256 signature in the X-Northwind-Signature header. Failed webhook deliveries are retried up to 8 times over 24 hours.
