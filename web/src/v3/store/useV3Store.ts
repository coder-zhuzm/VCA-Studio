import { create } from 'zustand'
import { type ModelRecord, v2Api } from '../../api/v2'
import { type V3CoverRecord, type V3OfflineStatus, type V3Preset, v3Api } from '../../api/v3'

export const DEFAULT_PRESET: V3Preset = {
  transpose_semitones: 0,
  index_rate: 0.7,
  protect: 0.33,
  rms_mix_rate: 0.8,
  filter_radius: 3,
  output_dir: '',
}

interface V3State {
  models: ModelRecord[]
  selectedModelId: string | null
  preset: V3Preset
  covers: V3CoverRecord[]
  offlineStatus: V3OfflineStatus | null
  loadingModels: boolean
  loadingCovers: boolean
  lastError: string | null

  loadModels: () => Promise<void>
  selectModel: (modelId: string | null) => Promise<void>
  updatePreset: (patch: Partial<V3Preset>) => void
  resetPreset: () => void
  saveCurrentPreset: () => Promise<void>
  loadCovers: () => Promise<void>
  setCoversSnapshot: (covers: V3CoverRecord[]) => void
  upsertCover: (cover: V3CoverRecord) => void
  loadOfflineStatus: () => Promise<void>
  toggleOfflineMode: (enabled: boolean) => Promise<void>
  setError: (err: string | null) => void
}

const LAST_MODEL_STORAGE_KEY = 'vca_v3_last_model_id'

export const useV3Store = create<V3State>((set, get) => ({
  models: [],
  selectedModelId: null,
  preset: { ...DEFAULT_PRESET },
  covers: [],
  offlineStatus: null,
  loadingModels: false,
  loadingCovers: false,
  lastError: null,

  loadModels: async () => {
    set({ loadingModels: true })
    try {
      const res = await v2Api.listModels()
      const models = res.models || []
      const cur = get().selectedModelId
      const stored = window.localStorage.getItem(LAST_MODEL_STORAGE_KEY)
      let chosen = cur && models.some((m) => m.id === cur) ? cur : null
      if (!chosen && stored && models.some((m) => m.id === stored)) chosen = stored
      if (!chosen) {
        const def = models.find((m) => m.is_default) ?? models[0]
        chosen = def ? def.id : null
      }
      set({ models, selectedModelId: chosen, loadingModels: false })
      if (chosen) {
        try {
          const pr = await v3Api.getModelPreset(chosen)
          set({ preset: { ...DEFAULT_PRESET, ...pr.preset } })
        } catch {
          // ignore preset fetch failure
        }
      }
    } catch (err) {
      set({ loadingModels: false, lastError: String(err) })
    }
  },

  selectModel: async (modelId) => {
    set({ selectedModelId: modelId })
    if (modelId) {
      window.localStorage.setItem(LAST_MODEL_STORAGE_KEY, modelId)
      try {
        const pr = await v3Api.getModelPreset(modelId)
        set({ preset: { ...DEFAULT_PRESET, ...pr.preset } })
      } catch {
        set({ preset: { ...DEFAULT_PRESET } })
      }
    }
  },

  updatePreset: (patch) => set((s) => ({ preset: { ...s.preset, ...patch } })),

  resetPreset: () => set({ preset: { ...DEFAULT_PRESET } }),

  saveCurrentPreset: async () => {
    const mid = get().selectedModelId
    if (!mid) return
    const res = await v3Api.saveModelPreset(mid, get().preset)
    set({ preset: { ...DEFAULT_PRESET, ...res.preset } })
  },

  loadCovers: async () => {
    set({ loadingCovers: true })
    try {
      const res = await v3Api.listCovers(80)
      set({ covers: res.covers || [], loadingCovers: false })
    } catch (err) {
      set({ loadingCovers: false, lastError: String(err) })
    }
  },

  setCoversSnapshot: (covers) => set({ covers }),

  upsertCover: (cover) =>
    set((s) => {
      const idx = s.covers.findIndex((c) => c.id === cover.id)
      if (idx === -1) return { covers: [cover, ...s.covers] }
      const next = [...s.covers]
      next[idx] = cover
      return { covers: next }
    }),

  loadOfflineStatus: async () => {
    try {
      const st = await v3Api.getOfflineStatus()
      set({ offlineStatus: st })
    } catch {
      // ignore if offline endpoint unavailable
    }
  },

  toggleOfflineMode: async (enabled) => {
    const st = await v3Api.setOfflineMode(enabled)
    set({ offlineStatus: st })
  },

  setError: (lastError) => set({ lastError }),
}))
