export class ApiError extends Error {
  constructor(kind, message, status) {
    super(message)
    this.kind = kind // 'unreachable' (no response at all) or 'http' (the service answered with an error)
    this.status = status
  }
}

export async function requestJson(url, options) {
  let res
  try {
    res = await fetch(url, options)
  } catch {
    throw new ApiError('unreachable', 'Service not reachable')
  }
  let data = null
  try {
    data = await res.json()
  } catch {
    // body was not JSON
  }
  if (!res.ok) throw new ApiError('http', data?.error ?? `Request failed (${res.status})`, res.status)
  return data
}
