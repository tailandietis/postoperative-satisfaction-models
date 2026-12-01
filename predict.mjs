export async function predict({ operation, model, features }, { baseUrl = "", signal } = {}) {
  const response = await fetch(`${baseUrl.replace(/\/$/, "")}/api/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ operation, model, features }),
    signal,
  });
  const result = await response.json();
  if (!response.ok) {
    throw new Error(result.error ?? `Ошибка запроса: ${response.status}`);
  }
  return result;
}
