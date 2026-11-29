import {
  Alert,
  Button,
  Card,
  Col,
  Divider,
  Input,
  Progress,
  Row,
  Select,
  Slider,
  Space,
  Switch,
  Tag,
  Typography,
  Upload,
  message,
} from 'antd'
import { useEffect, useState } from 'react'
import {
  type DaoziWarning,
  type JobRecord,
  type ModelRecord,
  type PitchAdvice,
  type ProjectRecord,
  type VocalScore,
  getAudioStreamUrl,
  getProjectAudioUrl,
  subscribeJobs,
  v2Api,
} from '../api/v2'
import { PitchRollCanvas } from '../components/PitchRollCanvas'
import { RangeAudioPlayer } from '../components/RangeAudioPlayer'

export function Workbench() {
  const [projects, setProjects] = useState<ProjectRecord[]>([])
  const [models, setModels] = useState<ModelRecord[]>([])
  const [projectId, setProjectId] = useState<string>('')
  const [project, setProject] = useState<ProjectRecord | null>(null)
  const [newProjName, setNewProjName] = useState('')
  const [selectedModelId, setSelectedModelId] = useState<string>('')

  const [score, setScore] = useState<VocalScore | null>(null)
  const [selectedPhraseId, setSelectedPhraseId] = useState<string | null>(null)
  const [lyricDrafts, setLyricDrafts] = useState<Record<string, string>>({})
  const [daoziWarnings, setDaoziWarnings] = useState<DaoziWarning[]>([])
  const [pitchAdvice, setPitchAdvice] = useState<PitchAdvice | null>(null)

  // Red Line #8: Scale Lock MUST default to ON
  const [scaleLock, setScaleLock] = useState(true)
  const [loudnessPreset, setLoudnessPreset] = useState<'hot' | 'streaming'>('streaming')
  const [activeJob, setActiveJob] = useState<JobRecord | null>(null)
  const [audioVersion, setAudioVersion] = useState(1)

  const loadList = async () => {
    const [pRes, mRes] = await Promise.all([v2Api.listProjects(), v2Api.listModels()])
    setProjects(pRes.projects)
    setModels(mRes.models)
    if (!projectId && pRes.projects.length > 0) {
      setProjectId(pRes.projects[0].id)
    }
    if (!selectedModelId && mRes.models.length > 0) {
      const def = mRes.models.find((m) => m.is_default) ?? mRes.models[0]
      setSelectedModelId(def.id)
    }
  }

  const loadProject = async (pid: string) => {
    if (!pid) return
    const res = await v2Api.getProject(pid)
    setProject(res.project)
    const sc = res.project.score as VocalScore
    if (sc && Array.isArray(sc.phrases)) {
      setScore(sc)
      const drafts: Record<string, string> = {}
      for (const phr of sc.phrases) drafts[phr.id] = phr.new_lyrics || phr.orig_lyrics
      setLyricDrafts(drafts)
      if (!selectedPhraseId && sc.phrases.length > 0) {
        setSelectedPhraseId(sc.phrases[0].id)
      }
    } else {
      setScore(null)
    }
  }

  useEffect(() => {
    void loadList()
    const unsub = subscribeJobs((job) => {
      setActiveJob(job)
      if (job.status === 'succeeded' || job.status === 'failed') {
        setAudioVersion((v) => v + 1)
        if (job.project_id) {
          void loadProject(job.project_id)
        }
      }
    })
    return unsub
  }, [])

  useEffect(() => {
    if (projectId) void loadProject(projectId)
  }, [projectId])

  const handleCreateProject = async () => {
    if (!newProjName.trim()) {
      message.warning('请输入翻唱项目名称')
      return
    }
    const res = await v2Api.createProject(newProjName.trim(), selectedModelId || undefined)
    setNewProjName('')
    await loadList()
    setProjectId(res.project.id)
    message.success('翻唱项目已创建')
  }

  const handleSmartPitch = async () => {
    if (!project) return
    try {
      const res = await v2Api.getPitchAdvice(project.id, selectedModelId || undefined)
      setPitchAdvice(res.advice)
      if (score) {
        const next: VocalScore = {
          ...score,
          transpose_vocal_semitones: res.advice.transpose_vocal_semitones,
          transpose_inst_semitones: res.advice.transpose_inst_semitones,
        }
        setScore(next)
        await v2Api.saveScore(project.id, next)
      }
      message.success(res.advice.reason)
    } catch (err) {
      message.error(String(err))
    }
  }

  const handleTransposeChange = async (field: 'transpose_vocal_semitones' | 'transpose_inst_semitones', val: number) => {
    if (!project || !score) return
    const next: VocalScore = { ...score, [field]: val }
    setScore(next)
    await v2Api.saveScore(project.id, next)
  }

  const handleReflow = async (phraseId: string) => {
    if (!project) return
    try {
      const res = await v2Api.reflowPhrase(project.id, phraseId, lyricDrafts[phraseId] ?? '')
      setScore(res.score)
      setDaoziWarnings(res.warnings)
      message.success('已按任意字数自动排音')
    } catch (err) {
      message.error(String(err))
    }
  }

  const handleNotePitchChange = (phraseId: string, noteId: string, newMidi: number) => {
    if (!score) return
    const next: VocalScore = {
      ...score,
      phrases: score.phrases.map((p) =>
        p.id !== phraseId
          ? p
          : {
              ...p,
              dirty: true,
              notes: p.notes.map((n) => (n.id === noteId ? { ...n, midi: newMidi } : n)),
            },
      ),
    }
    setScore(next)
  }

  const handleSaveScore = async () => {
    if (!project || !score) return
    await v2Api.saveScore(project.id, score)
    message.success('乐谱修改已保存')
  }

  const handleRenderPhrase = async (phraseIds?: string[]) => {
    if (!project) return
    if (score) await v2Api.saveScore(project.id, score)
    const res = await v2Api.renderPhrases(project.id, phraseIds, selectedModelId || undefined)
    setActiveJob(res.job)
    message.info(phraseIds ? '正在增量重渲染单句...' : '正在渲染全曲改词导唱...')
  }

  const activePhrase = score?.phrases.find((p) => p.id === selectedPhraseId) ?? null

  return (
    <Space direction="vertical" size={14} style={{ width: '100%' }}>
      {/* Top bar: Project selector + upload + pipeline triggers */}
      <Card size="small" title="零乐理改高改词工作台（Smart Pitch + 任意增减字 + Scale Lock + ACE Studio 桥）">
        <Space wrap size={10}>
          <Input
            placeholder="新建翻唱项目名"
            value={newProjName}
            onChange={(e) => setNewProjName(e.target.value)}
            style={{ width: 180 }}
          />
          <Button onClick={() => void handleCreateProject()}>新建</Button>
          <Select
            style={{ width: 200 }}
            placeholder="选择项目"
            value={projectId || undefined}
            onChange={setProjectId}
            options={projects.map((p) => ({ value: p.id, label: p.name }))}
          />
          <Select
            style={{ width: 190 }}
            placeholder="目标 RVC 48k 模型"
            value={selectedModelId || undefined}
            onChange={setSelectedModelId}
            options={models.map((m) => ({ value: m.id, label: `${m.name} (${m.sample_rate / 1000}k)` }))}
          />

          {project && (
            <>
              <Upload
                showUploadList={false}
                accept=".wav,.flac,.mp3,.m4a"
                customRequest={async ({ file, onSuccess, onError }) => {
                  try {
                    await v2Api.uploadProjectSource(project.id, file as File)
                    message.success('原曲已上传')
                    await loadProject(project.id)
                    setAudioVersion((v) => v + 1)
                    onSuccess?.({}, new XMLHttpRequest())
                  } catch (err) {
                    message.error(String(err))
                    onError?.(err as Error)
                  }
                }}
              >
                <Button>上传原曲</Button>
              </Upload>
              <Button
                onClick={async () => {
                  const res = await v2Api.separateProject(project.id)
                  setActiveJob(res.job)
                  message.info('已启动三段高保真分离')
                }}
              >
                1. 三段分离
              </Button>
              <Button
                onClick={async () => {
                  const res = await v2Api.transcribeProject(project.id)
                  setActiveJob(res.job)
                  message.info('已启动原曲扒谱与调式识别')
                }}
              >
                2. 原曲扒谱
              </Button>
              <Button type="primary" onClick={() => void handleSmartPitch()}>
                一键智能定调
              </Button>
            </>
          )}
        </Space>

        {pitchAdvice && (
          <Alert style={{ marginTop: 10 }} type="info" showIcon message={pitchAdvice.reason} />
        )}

        {/* Pitch sliders + ACE Studio Bridge + Auto-Mix */}
        {project && (
          <>
            <Divider style={{ margin: '12px 0' }} />
            <Row gutter={16} align="middle">
              <Col span={8}>
                <Space direction="vertical" size={2} style={{ width: '100%' }}>
                  <Typography.Text style={{ fontSize: 12 }}>
                    人声升降调：{score?.transpose_vocal_semitones ?? 0} 半音
                  </Typography.Text>
                  <Slider
                    min={-12}
                    max={12}
                    value={score?.transpose_vocal_semitones ?? 0}
                    onChange={(v) => void handleTransposeChange('transpose_vocal_semitones', v)}
                  />
                </Space>
              </Col>
              <Col span={8}>
                <Space direction="vertical" size={2} style={{ width: '100%' }}>
                  <Typography.Text style={{ fontSize: 12 }}>
                    伴奏升降调：{score?.transpose_inst_semitones ?? 0} 半音（建议 -5 ~ +5）
                  </Typography.Text>
                  <Slider
                    min={-5}
                    max={5}
                    value={score?.transpose_inst_semitones ?? 0}
                    onChange={(v) => void handleTransposeChange('transpose_inst_semitones', v)}
                  />
                </Space>
              </Col>
              <Col span={8}>
                <Space wrap>
                  <Button
                    href={v2Api.exportMidiUrl(project.id)}
                    target="_blank"
                    disabled={!score?.phrases?.length}
                  >
                    导出 ACE .mid
                  </Button>
                  <Upload
                    showUploadList={false}
                    accept=".mid,.midi"
                    customRequest={async ({ file, onSuccess, onError }) => {
                      try {
                        const res = await v2Api.importMidi(project.id, file as File)
                        setScore(res.score)
                        message.success('已导入 ACE Studio .mid')
                        onSuccess?.({}, new XMLHttpRequest())
                      } catch (err) {
                        message.error(String(err))
                        onError?.(err as Error)
                      }
                    }}
                  >
                    <Button>导入 .mid</Button>
                  </Upload>
                  <Upload
                    showUploadList={false}
                    accept=".wav,.flac"
                    customRequest={async ({ file, onSuccess, onError }) => {
                      try {
                        await v2Api.importAceVocal(project.id, file as File)
                        message.success('已导入 ACE 导唱干声，可直接混音/过模')
                        await loadProject(project.id)
                        onSuccess?.({}, new XMLHttpRequest())
                      } catch (err) {
                        message.error(String(err))
                        onError?.(err as Error)
                      }
                    }}
                  >
                    <Button>导入 ACE 干声</Button>
                  </Upload>
                </Space>
              </Col>
            </Row>

            <Divider style={{ margin: '10px 0' }} />
            <Space wrap size={16}>
              <Select
                size="small"
                value={loudnessPreset}
                onChange={setLoudnessPreset}
                style={{ width: 170 }}
                options={[
                  { value: 'hot', label: '短视频/热歌 (-10.5 LUFS)' },
                  { value: 'streaming', label: '流媒体标准 (-14.0 LUFS)' },
                ]}
              />
              <Button
                type="primary"
                onClick={async () => {
                  const res = await v2Api.autoMix(project.id, loudnessPreset)
                  setActiveJob(res.job)
                  message.info('已启动棚级自动混音与母带')
                }}
              >
                4. 一键棚级混音母带
              </Button>
              <RangeAudioPlayer
                label="成品试听 (HTTP Range)"
                src={project.output_path ? getProjectAudioUrl(project.id, 'final', audioVersion) : null}
              />
              <RangeAudioPlayer
                label="改词人声"
                src={
                  project.stems?.rendered_lead_vocal
                    ? getProjectAudioUrl(project.id, 'rendered_lead_vocal', audioVersion)
                    : null
                }
              />
            </Space>
          </>
        )}
      </Card>

      {activeJob && (
        <Card size="small" title={`任务状态：${activeJob.job_type} (${activeJob.stage})`}>
          <Progress
            percent={Math.round(activeJob.progress)}
            status={activeJob.status === 'failed' ? 'exception' : activeJob.status === 'succeeded' ? 'success' : 'active'}
          />
          {activeJob.error && <Alert type="error" message={activeJob.error} style={{ marginTop: 8 }} />}
        </Card>
      )}

      {/* Main Split: Left Phrase Lyric Reflow + Right Scale-Locked Canvas Pitch Roll */}
      {score && score.phrases.length > 0 ? (
        <Row gutter={16}>
          <Col span={9}>
            <Card
              size="small"
              title="分句任意增减字编辑（像改字幕一样改词）"
              extra={
                <Button size="small" type="primary" onClick={() => void handleRenderPhrase()}>
                  全曲增量渲染
                </Button>
              }
            >
              <Space direction="vertical" size={10} style={{ width: '100%', maxHeight: 540, overflowY: 'auto' }}>
                {score.phrases.map((phr) => {
                  const isSel = phr.id === selectedPhraseId
                  return (
                    <Card
                      key={phr.id}
                      size="small"
                      style={{
                        borderColor: isSel ? '#1677ff' : undefined,
                        background: isSel ? '#f0f7ff' : undefined,
                      }}
                      onClick={() => setSelectedPhraseId(phr.id)}
                    >
                      <Space style={{ width: '100%', justifyContent: 'space-between', marginBottom: 6 }}>
                        <Typography.Text strong>
                          第 {phr.index + 1} 句 ({phr.start.toFixed(1)}s - {phr.end.toFixed(1)}s)
                        </Typography.Text>
                        <Space size={4}>
                          {phr.dirty && <Tag color="orange">待重渲染</Tag>}
                          <Button
                            size="small"
                            onClick={(e) => {
                              e.stopPropagation()
                              void handleRenderPhrase([phr.id])
                            }}
                          >
                            单句重渲染
                          </Button>
                        </Space>
                      </Space>
                      <Space.Compact style={{ width: '100%' }}>
                        <Input
                          value={lyricDrafts[phr.id] ?? phr.new_lyrics}
                          onChange={(e) =>
                            setLyricDrafts((prev) => ({ ...prev, [phr.id]: e.target.value }))
                          }
                          placeholder="输入任意字数新歌词..."
                        />
                        <Button type="primary" onClick={() => void handleReflow(phr.id)}>
                          自动排字
                        </Button>
                      </Space.Compact>
                    </Card>
                  )
                })}
              </Space>

              {daoziWarnings.length > 0 && (
                <Alert
                  style={{ marginTop: 10 }}
                  type="warning"
                  showIcon
                  message="中文倒字提示"
                  description={daoziWarnings.map((w) => w.reason).join('；')}
                />
              )}
            </Card>
          </Col>

          <Col span={15}>
            <Card
              size="small"
              title={
                <Space>
                  <span>汉字音高条（拖拽调整音高）</span>
                  <Tag color="blue">
                    调式：{score.detected_key?.root} {score.detected_key?.mode}
                  </Tag>
                </Space>
              }
              extra={
                <Space>
                  <Typography.Text style={{ fontSize: 12 }}>
                    调内防跑调吸附 (Scale Lock，按住 Alt 临时解锁)
                  </Typography.Text>
                  <Switch checked={scaleLock} onChange={setScaleLock} />
                  <Button size="small" onClick={() => void handleSaveScore()}>
                    保存音高
                  </Button>
                </Space>
              }
            >
              <PitchRollCanvas
                score={score}
                selectedPhraseId={selectedPhraseId}
                scaleLock={scaleLock}
                onNotePitchChange={handleNotePitchChange}
              />

              <Divider style={{ margin: '12px 0' }} />
              <RangeAudioPlayer
                label={activePhrase ? `单句循环试听 (${activePhrase.id})` : '单句试听'}
                src={
                  activePhrase?.rendered_wav
                    ? getAudioStreamUrl(activePhrase.rendered_wav, audioVersion)
                    : null
                }
                defaultLoop
              />
            </Card>
          </Col>
        </Row>
      ) : (
        <Card>
          <Typography.Text type="secondary">
            请先在上方创建或选择项目，上传原曲后执行「三段分离 → 原曲扒谱」（或直接导入 ACE Studio `.mid`），即可进入汉字音高条与改词工作台。
          </Typography.Text>
        </Card>
      )}
    </Space>
  )
}
