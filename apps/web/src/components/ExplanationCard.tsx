import { Card } from './Card'

export function ExplanationCard({ explanation, disclaimer }: { explanation: string; disclaimer: string }) {
  return (
    <Card title="结果解释">
      <p>{explanation}</p>
      <p className="muted">{disclaimer}</p>
    </Card>
  )
}
