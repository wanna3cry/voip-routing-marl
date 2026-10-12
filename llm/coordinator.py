"""
LLM-координатор (XAI-шар, п.4.4 плану) — генерує людське пояснення
routing-рішень поверх навченого IPPO-агента.

Архітектурно LLM НЕ приймає routing-рішень (це робить IPPO) — координатор
лише пояснює вже прийняте рішення природною мовою для operator-facing
dashboard. Це зберігає наукову строгість роботи (MDP/MARL — досліджуваний
алгоритм) і додає практичну цінність (explainability).

Модель: Claude Haiku 5.5 — найдешевша модель лінійки, достатня для
короткого структурованого пояснення на основі вже обчислених метрик.
"""
from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class RoutingDecisionContext:
    """Контекст одного routing-рішення для пояснення."""
    direction_id: str
    chosen_carrier_id: int
    price_eur_per_min: float          # ціна закупівлі carrier
    retail_eur_per_min: float         # тариф напрямку для клієнта
    asr: float
    acd_sec: float
    pdd_ms: float
    failover: bool                    # виклик пішов на запасний carrier через квоту
    alternative_carriers: list[dict]  # [{carrier_id, price, asr}, ...]
    call_succeeded: bool
    profit_cents: float = 0.0
    outcome: str = ""                 # answered / no_answer / network_fail (як у CDR)

    @property
    def margin_eur_per_min(self) -> float:
        return self.retail_eur_per_min - self.price_eur_per_min

    @property
    def outcome_text(self) -> str:
        return OUTCOME_TEXT.get(self.outcome, "успішний" if self.call_succeeded else "невдалий")


OUTCOME_TEXT = {
    "answered": "абонент відповів",
    "no_answer": "абонент не відповів (від маршруту не залежить)",
    "network_fail": "збій мережі carrier",
}

SYSTEM_PROMPT = (
    "Ти — асистент-аналітик системи маршрутизації VoIP-трафіку у wholesale-білінгу. "
    "Коротко (2-3 речення) поясни оператору, чому для виклику обрано цей маршрут (carrier) "
    "у порівнянні з альтернативами. Пиши українською, по суті, без вступних фраз. "
    "Враховуй маржу (тариф напрямку мінус ціна carrier; від'ємна = збиток), ASR як частку відповідей, "
    "PDD, failover через вичерпану квоту і фактичний результат виклику. Якщо абонент не відповів, "
    "це не провина маршруту; збій мережі натомість свідчить про якість carrier."
)


class LLMCoordinator:
    """
    Обгортка над Claude API для генерації пояснень routing-рішень.

    Якщо ANTHROPIC_API_KEY не встановлено — працює в режимі graceful degradation:
    повертає шаблонне пояснення без звернення до API (не блокує роботу dashboard).
    """

    # max_tokens із запасом: якщо модель спершу повертає блок міркувань (ThinkingBlock),
    # він теж витрачає ліміт, і на сам текст пояснення 200 токенів може не вистачити
    def __init__(self, model: str = "claude-haiku-5-5", max_tokens: int = 600):
        self.model = model
        self.max_tokens = max_tokens
        self._client = None
        self._api_available = False

        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if api_key:
            try:
                import anthropic
                self._client = anthropic.Anthropic(api_key=api_key)
                self._api_available = True
            except ImportError:
                pass  # пакет anthropic не встановлено — працюємо у fallback-режимі

    @property
    def is_available(self) -> bool:
        return self._api_available

    def explain_decision(self, ctx: RoutingDecisionContext) -> str:
        """
        Повертає текстове пояснення обраного маршруту.
        Fallback (без API-ключа): детерміноване шаблонне пояснення на основі метрик.
        """
        if not self._api_available:
            return self._fallback_explanation(ctx)

        alt_lines = "\n".join(
            f"  - carrier {a['carrier_id']}: ціна {a['price']:.4f} EUR/хв, ASR {a['asr']:.2f}"
            for a in ctx.alternative_carriers
        )
        user_prompt = (
            f"Напрямок: {ctx.direction_id}, тариф клієнта {ctx.retail_eur_per_min:.4f} EUR/хв\n"
            f"Обраний carrier: {ctx.chosen_carrier_id}"
            f"{' (failover: основний carrier вичерпав квоту)' if ctx.failover else ''}\n"
            f"  ціна: {ctx.price_eur_per_min:.4f} EUR/хв, маржа: {ctx.margin_eur_per_min:+.4f} EUR/хв, "
            f"ASR: {ctx.asr:.2f}, ACD: {ctx.acd_sec:.0f}с, PDD: {ctx.pdd_ms:.0f}мс\n"
            f"Результат виклику: {ctx.outcome_text}, "
            f"прибуток {ctx.profit_cents:.2f} євроцентів\n"
            f"Альтернативні маршрути:\n{alt_lines or '  (немає даних)'}\n\n"
            f"Поясни коротко, чому обрано саме цей маршрут."
        )

        try:
            message = self._client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user_prompt}],
            )
            # content[0] не завжди текстовий блок — модель може повертати
            # ThinkingBlock першим (extended thinking), тому шукаємо явно
            # перший блок типу "text", а не беремо індекс [0] наосліп.
            for block in message.content:
                if getattr(block, "type", None) == "text":
                    return block.text.strip()
            # Жодного text-блоку не знайдено (нетипова відповідь API)
            return self._fallback_explanation(ctx) + " [LLM API: відповідь без text-блоку]"
        except Exception as e:
            # Мережева помилка / rate limit / etc. — не ламаємо dashboard
            return f"{self._fallback_explanation(ctx)} [LLM API недоступний: {e}]"

    @staticmethod
    def _fallback_explanation(ctx: RoutingDecisionContext) -> str:
        """Шаблонне пояснення без LLM — використовується коли ANTHROPIC_API_KEY не встановлено."""
        failover = " після failover" if ctx.failover else ""
        return (
            f"Маршрут через carrier {ctx.chosen_carrier_id}{failover}: ціна "
            f"{ctx.price_eur_per_min:.4f} EUR/хв при тарифі {ctx.retail_eur_per_min:.4f} "
            f"(маржа {ctx.margin_eur_per_min:+.4f} EUR/хв), ASR={ctx.asr:.2f}. "
            f"Результат: {ctx.outcome_text}, прибуток {ctx.profit_cents:.2f} ц. "
            f"(Пояснення мовної моделі вимкнено: не встановлено ANTHROPIC_API_KEY.)"
        )
