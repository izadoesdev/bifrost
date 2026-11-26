package warp

import (
	"context"
	"errors"
	"path/filepath"
	"sync"
	"testing"
	"time"

	"github.com/maximhq/bifrost/framework/configstore/tables"
	"github.com/maximhq/bifrost/framework/logstore"
	"github.com/maximhq/bifrost/framework/vectorstore"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// Reads that choose different stores at once leave the choice and the store
// calls reach in step: whichever read lands last, the store in use is the one
// the choice names.
func TestWarpVectorStoreChoiceAndStoreChangeTogether(t *testing.T) {
	stores, _, _ := warpStoresForTest()
	service := serviceForTest(t, nil, WithConfigStore(&recordingStore{row: validWarpConfigRow()}), WithVectorStores(stores))
	rows := []*tables.TableWarpConfig{{VectorStore: ""}, {VectorStore: "warp-qdrant"}}
	for round := range 50 {
		var wg sync.WaitGroup
		for i := range 8 {
			wg.Add(1)
			go func() {
				defer wg.Done()
				service.followVectorStore(rows[(i+round)%2])
			}()
		}
		wg.Wait()
		selection := service.selection.Load()
		require.Same(t, selection.store(), service.currentVectorStore(), "round %d: the choice names the store in use", round)
	}
}

// A store holding Warp's vectors that cannot be reached now (it failed at
// startup) keeps a deleted log's delete queued: the reachable stores lose the
// vector at once, and a retry reaches them again and keeps the row for the
// unreachable one. A store no longer configured at all holds nothing anyone can
// reach, so it does not keep deletes queued.
func TestWarpDeletesStayQueuedWhileAStoreHoldingVectorsIsUnreachable(t *testing.T) {
	ctx := context.Background()
	stores, _, qdrant := warpStoresForTest()
	row := validWarpConfigRow()
	row.VectorStore = "warp-qdrant"
	left := `["down"]`
	row.PreviousVectorStores = &left
	service := serviceForTest(t, nil, WithConfigStore(&recordingStore{row: row}), WithVectorStores(stores),
		WithLogReader(topicTestReader(t, map[string]logstore.Log{})))
	namespace := service.configViewFromRow(row).LogVectorStoreNamespace
	require.NoError(t, qdrant.Add(ctx, namespace, "gone", []float32{1, 0}, map[string]interface{}{"warp_log": true}))

	service.ForgetLogs(ctx, []string{"gone"})
	assert.Empty(t, qdrant.idsIn(namespace), "the reachable store loses the vector at once")
	assert.Contains(t, pendingVectorDeletes(t, service), "gone", "the unreachable store keeps the delete queued")

	done, err := service.retryVectorDeletes(ctx)
	require.NoError(t, err)
	assert.Zero(t, done)
	assert.Contains(t, pendingVectorDeletes(t, service), "gone", "still queued while the store is down")

	removed := `["no-longer-configured"]`
	row.PreviousVectorStores = &removed
	done, err = service.retryVectorDeletes(ctx)
	require.NoError(t, err)
	assert.Equal(t, 1, done, "a store gone from config.json does not hold the queue")
	assert.NotContains(t, pendingVectorDeletes(t, service), "gone")
}

// When the configuration cannot be read, which stores hold the vectors is not
// known, so every delete is queued for the retry, even when the primary store
// (the only one known without the configuration) is down.
func TestWarpDeletesAreQueuedWhenTheConfigurationCannotBeRead(t *testing.T) {
	ctx := context.Background()
	named := newFakeWarpVectorStore()
	stores := &fakeVectorStores{
		primary: &vectorstore.NamedStore{Name: "shared", Type: "weaviate", ID: "weaviate+http://shared", Primary: true, Status: vectorstore.StoreFailed, Err: errors.New("refused")},
		named:   []*vectorstore.NamedStore{{Name: "warp-qdrant", Type: "qdrant", ID: "qdrant://warp:6334", Status: vectorstore.StoreConnected, Store: named}},
	}
	row := validWarpConfigRow()
	row.VectorStore = "warp-qdrant"
	config := &flakyConfigStore{recordingStore: &recordingStore{row: row}, err: errors.New("database is closed")}
	service := serviceForTest(t, nil, WithConfigStore(config), WithVectorStores(stores),
		WithLogReader(topicTestReader(t, map[string]logstore.Log{})))

	service.ForgetLogs(ctx, []string{"a", "b"})
	pending := pendingVectorDeletes(t, service)
	assert.Contains(t, pending, "a")
	assert.Contains(t, pending, "b")
	assert.Empty(t, pending["a"], "the namespace is read when the retry runs")
}

// A persistent Chromem store the index moved away from is opened again after a
// restart, which nothing indexed there does any more: without it the store
// cannot filter or count Warp's namespace, and its vectors escape retention and
// the storage limit.
func TestWarpReopensAStoreItMovedAwayFromAfterARestart(t *testing.T) {
	ctx := context.Background()
	path := filepath.Join(t.TempDir(), "old-chromem")
	open := func() vectorstore.VectorStore {
		t.Helper()
		store, err := vectorstore.NewVectorStore(ctx, &vectorstore.Config{Enabled: true, Type: vectorstore.VectorStoreTypeChromem, Config: vectorstore.ChromemConfig{Path: path}}, nil)
		require.NoError(t, err)
		return store
	}
	row := assignTestRow()
	row.VectorStore = "warp-qdrant"
	left := `["old-chromem"]`
	row.PreviousVectorStores = &left
	namespace := (&Service{}).configViewFromRow(row).LogVectorStoreNamespace

	before := open()
	_, err := ensureWarpNamespace(ctx, before, namespace, row.EmbeddingDimension)
	require.NoError(t, err)
	stale := time.Now().Add(-365 * 24 * time.Hour).Unix()
	require.NoError(t, before.Add(ctx, namespace, "stale", []float32{1, 0, 0}, map[string]interface{}{"warp_log": true, "timestamp": stale}))
	require.NoError(t, before.Close(ctx, ""))

	restarted := open() // the same directory, opened by a new process: no namespace is open yet
	stores, _, _ := warpStoresForTest()
	stores.named = append(stores.named, &vectorstore.NamedStore{Name: "old-chromem", Type: vectorstore.VectorStoreTypeChromem, ID: "chromem://" + path, Status: vectorstore.StoreConnected, Store: restarted})
	service := serviceForTest(t, nil, WithConfigStore(&recordingStore{row: row}), WithVectorStores(stores),
		WithLogReader(topicTestReader(t, map[string]logstore.Log{})), WithEmbeddingExecutor(assignTestEmbedding))

	indexes := service.VectorStorageLimitIndexes(ctx)
	require.Len(t, indexes, 2)
	count, err := restarted.CountVectors(ctx, namespace, indexes[1].Filter)
	require.NoError(t, err, "the storage limit can count the store it moved away from")
	assert.EqualValues(t, 1, count)

	service.SetVectorRetention(func(store string) int {
		if store == "old-chromem" {
			return 30
		}
		return 0
	})
	swept, err := service.sweepExpiredVectors(ctx, time.Now())
	require.NoError(t, err)
	assert.Equal(t, 1, swept, "retention reaches it")
}

// staleFirstRead serves one stale row to the next read, as a save that read
// before another save committed has seen, and the stored row after.
type staleFirstRead struct {
	*recordingStore
	stale *tables.TableWarpConfig
}

func (s *staleFirstRead) GetWarpConfig(ctx context.Context) (*tables.TableWarpConfig, error) {
	if stale := s.stale; stale != nil {
		s.stale = nil
		return stale, nil
	}
	return s.recordingStore.GetWarpConfig(ctx)
}

// The stores the index moved away from are recorded from the row a save
// replaces, not from the save's earlier read: a save that read before another
// save moved the index keeps the store that move left behind on the list, so
// its vectors still follow log deletes and retention.
func TestWarpVectorStoreHistoryIsTakenFromTheRowASaveReplaces(t *testing.T) {
	ctx := context.Background()
	stores, _, _ := warpStoresForTest()
	stored := validWarpConfigRow()
	stored.VectorStore = "warp-qdrant"
	left := `[""]`
	stored.PreviousVectorStores = &left // another save just moved the index off the primary store
	stale := validWarpConfigRow()       // what this save read before that move committed
	store := &staleFirstRead{recordingStore: &recordingStore{row: stored}, stale: stale}
	service := serviceForTest(t, nil, WithConfigStore(store), WithVectorStores(stores))

	_, err := service.SaveConfig(ctx, inputFromJSON(t, `{"enabled": true, "provider": "openai", "model": "gpt-4o"}`))
	require.NoError(t, err)
	assert.Equal(t, []string{"warp-qdrant"}, previousVectorStores(store.row), "the store the stale save moved the index off is kept on the list")
}
