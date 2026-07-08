const features = [
  ['音色识别', '输出钢琴类别、Top3 候选和综合置信度。'],
  ['频谱分析', '展示波形、STFT、Mel 和 MFCC 等真实计算结果。'],
  ['音色评分', '根据类别概率和训练集评分表计算低中高音评分。'],
  ['报告导出', '生成面向用户的 HTML 分析报告。'],
]

export function FeatureCards() {
  return (
    <div className="feature-grid">
      {features.map(([title, text]) => (
        <div className="feature-card" key={title}>
          <h3>{title}</h3>
          <p>{text}</p>
        </div>
      ))}
    </div>
  )
}
