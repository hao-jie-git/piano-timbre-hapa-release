import { useState } from 'react'
import { uploadAudio } from '../api/audio'
import type { UploadResult } from '../types'
import { Button } from './Button'

export function AudioUploadPanel({ onUploaded }: { onUploaded: (result: UploadResult, file: File) => void }) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [dragging, setDragging] = useState(false)

  async function handleFile(file?: File) {
    if (!file) return
    setBusy(true)
    setError('')
    try {
      const result = await uploadAudio(file)
      onUploaded(result, file)
    } catch (exc) {
      setError(exc instanceof Error ? exc.message : '上传失败')
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="upload-panel">
      <label
        className={dragging ? 'dropzone drag-active' : 'dropzone'}
        onDragOver={(event) => {
          event.preventDefault()
          setDragging(true)
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(event) => {
          event.preventDefault()
          setDragging(false)
          void handleFile(event.dataTransfer.files?.[0])
        }}
      >
        <input type="file" accept=".wav,.wave,.flac,.mp3,.m4a,.aac,.ogg,.aiff,.aif,audio/*" onChange={(event) => void handleFile(event.target.files?.[0])} />
        <strong>拖拽或点击上传音频</strong>
        <span>支持 wav、flac、mp3、m4a、aac、ogg、aiff</span>
        <small>原始文件会保留；分析副本保存为 32-bit float WAV，不进行有损再编码。</small>
      </label>
      <Button disabled={busy} variant="secondary" type="button">
        {busy ? '正在处理' : '等待上传'}
      </Button>
      {error ? <p className="warning-text">{error}</p> : null}
    </div>
  )
}
